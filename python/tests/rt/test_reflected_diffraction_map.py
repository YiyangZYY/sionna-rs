"""Reflected UTD grid increments against Sionna RT 2.2.1-style dual-polarized paths."""

import pytest
import torch
from conftest import gpu, load

import sionna_rs.rt as rt
from sionna_rs.rt.constants import InteractionType


GRID = dict(
    center=[-3.625, .125, 3.25], size=[1.5, 1.], cell_size=[.5, .5], max_depth=2,
    los=False, diffraction=True, specular_reflection=True, refraction=False,
    reflection_model="jones", samples_per_tx=0,
)


def _network(device, dtype):
    data = load("rt/reflected_diffraction.npz")
    scene = rt.load_scene(rt.scenes.box_knife, merge_shapes=False, dtype=dtype, device=device)
    scene.frequency = 3.5e9
    scene.tx_array = rt.PlanarArray(1, 2, pattern="iso", polarization="VH", dtype=dtype, device=device)
    scene.rx_array = rt.PlanarArray(1, 1, pattern="iso", polarization="VH", dtype=dtype, device=device)
    scene.set_transmitters(data["tx"], orientations=[[.23, .05, -.2], [-.3, .17, .15]],
                           powers_dbm=[30., 27.])
    beam = torch.tensor([[.1, .4j, .3 + .2j, .1j], [-.2j, .8, .4j, -.17]], device=device,
                        dtype=torch.complex128 if dtype == torch.float64 else torch.complex64)
    return rt.Network(scene), beam


def _path_power(scene, grid, beam):
    for i, point in enumerate(grid.cell_centers.reshape(-1, 3)):
        scene.add(rt.Receiver(f"r{i}", point, dtype=scene.dtype, device=scene.device))
    paths = rt.PathSolver()(scene, max_depth=2, samples_per_src=1024, los=False, refraction=False,
                            diffraction=True, specular_reflection=True, reflected_diffraction=True)
    # Combine TX ports coherently, then add powers across RX ports and paths.
    field = (paths.a_complex.detach() * beam[None, None, :, :, None]).sum(3)
    power = field.abs().square().sum(1)
    first, second = paths.interactions.unbind(2)
    spec, diff = InteractionType.SPECULAR, InteractionType.DIFFRACTION
    total = 0.
    for a, b in ((spec, diff), (diff, spec)):
        mask = paths.valid & (first == a) & (second == b)
        contribution = power.masked_fill(~mask, 0.).sum(-1)
        assert (contribution > 0).all()
        total = total + contribution
    return total.T.reshape_as(grid.path_gain)


@torch.no_grad()
def test_element_power_matches_sionna_reflected_paths():
    data = load("rt/reflected_diffraction.npz")
    assert str(data["version"]) == "2.2.1"
    scene = rt.load_scene(rt.scenes.box_knife, merge_shapes=False, device="cpu")
    scene.frequency = 3.5e9
    scene.tx_array = rt.PlanarArray(1, 1, pattern="iso", polarization="VH")
    scene.set_transmitters(data["tx"])
    # Element mode sums RX powers and averages over two independent TX polarizations.
    power = torch.from_numpy(data["a"]).abs().square().sum((1, 2)) * .5
    solver = rt.RadioMapSolver()
    for i, center in enumerate(data["rx"]):
        options = GRID | dict(center=center, size=[.5, .5], precoding_vec="element")
        direct = solver(scene, **options)
        mixed = solver(scene, reflected_diffraction=True, **options)
        expected = torch.stack([
            power[(data["receiver"] == i) & (data["transmitter"] == t)].sum()
            for t in range(len(data["tx"]))
        ])
        # Sionna offsets the vertex by 1 mm at the edge during the image solve.
        increment = (mixed.path_gain - direct.path_gain).flatten()
        torch.testing.assert_close(increment, expected, rtol=.01, atol=0.)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_reflected_increment_and_beam_gradient_match_each_link(device):
    net, beam = _network(device, torch.float64)
    beam.requires_grad_()
    solver = rt.RadioMapSolver()
    # Zero launches isolate deterministic wedge terms from sampled specular rays.
    direct = solver(net.scene, precoding_vec=beam, **GRID)
    mixed = solver(net.scene, precoding_vec=beam, reflected_diffraction=True, **GRID)
    increment = mixed.path_gain - direct.path_gain
    expected = _path_power(net.scene, mixed, beam)
    torch.testing.assert_close(increment, expected, rtol=5e-5, atol=1e-16)
    grad, = torch.autograd.grad(increment.sum(), beam)
    reference, = torch.autograd.grad(expected.sum(), beam)
    assert torch.isfinite(grad).all() and (grad.norm(dim=1) > 0).all()
    torch.testing.assert_close(grad, reference, rtol=1e-4, atol=1e-15)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@torch.no_grad()
def test_sampled_reflections_and_tiled_network_coverage(device):
    net, beam = _network(device, torch.float32)
    solver = rt.RadioMapSolver()
    options = GRID | dict(samples_per_tx=1024, precoding_vec=beam)
    base = solver(net.scene, **options)
    full = solver(net.scene, reflected_diffraction=True, **options)
    expected = _path_power(net.scene, full, beam)
    torch.testing.assert_close(full.path_gain - base.path_gain, expected, rtol=5e-4, atol=1e-15)

    # Six cells split into a full tile and a shorter tail. Each TX has its own beam.
    reduced = net.coverage(reflected_diffraction=True, tx_batch_size=1, cell_batch_size=4, **options)
    torch.testing.assert_close(reduced.cell_ind, full.cell_ind)
    torch.testing.assert_close(reduced.rss, full.rss.max(0).values, rtol=5e-5, atol=1e-16)
    torch.testing.assert_close(reduced.interference, full.rss.min(0).values, rtol=5e-5, atol=1e-16)
    torch.testing.assert_close(reduced.sinr, full.sinr.max(0).values, rtol=1e-4, atol=0.)


def _same_coverage(actual, expected):
    torch.testing.assert_close(actual.cell_ind, expected.cell_ind)
    torch.testing.assert_close(actual.tx_positions, expected.tx_positions)
    for metric in ("rss", "interference", "sinr"):
        torch.testing.assert_close(getattr(actual, metric), getattr(expected, metric),
                                   rtol=5e-5, atol=0.)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@torch.no_grad()
def test_prepared_retrace_keeps_original_edges_and_reflectors(device):
    net, beam = _network(device, torch.float32)
    options = GRID | dict(reflected_diffraction=True, precoding_vec=beam, cell_batch_size=4)
    before = net.coverage(**options)
    sweep = net.prepare("tx0", **options)
    moved = [3.5, .65, 3.8]
    with net.scene.temporary_transmitters("tx0", positions=moved):
        expected = net.coverage(**options)
    assert not torch.allclose(before.sinr, expected.sinr)

    # Change the objects themselves as well as replacing the live BVH.
    for obj in net.scene.objects.values():
        obj.position = [100., 100., 100.]
    net.scene.edit(remove=list(net.scene.objects))
    assert not net.coverage(**options).rss.any()
    _same_coverage(sweep.solve(positions={"tx0": moved}), expected)
    _same_coverage(sweep.solve(), before)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@torch.no_grad()
def test_refinement_counts_deterministic_wedge_terms_once(device):
    net, beam = _network(device, torch.float32)
    options = GRID | dict(reflected_diffraction=True, precoding_vec=beam)
    del options["samples_per_tx"]
    # Both TXs reach the limit on their first refinement. The final result
    # must use the last reflection lattice plus just one set of exact paths.
    refined = net.adaptive_coverage(initial_samples=512, max_samples=1024, **options)
    assert refined.samples_per_tx == {"tx0": 1024, "tx1": 1024}
    assert refined.launched == {"tx0": 1536, "tx1": 1536}
    fixed = net.coverage(samples_per_tx=1024, **options)
    _same_coverage(refined.coverage, fixed)


@pytest.mark.parametrize("invalid", [dict(max_depth=1), dict(diffraction=False), dict(specular_reflection=False)])
def test_reflected_diffraction_requires_both_events_and_two_interactions(invalid):
    net, beam = _network("cpu", torch.float32)
    with pytest.raises(ValueError, match="reflected_diffraction"):
        net.coverage(reflected_diffraction=True, precoding_vec=beam, **(GRID | invalid))

"""Site-specific arrays and coverage compared with individual Sionna-style maps."""

import math

import pytest
import torch
from conftest import gpu, load

import sionna_rs.rt as rt
from sionna_rs.rt.rcs import RCSSolver


def _mixed(device):
    scene = rt.load_scene(rt.scenes.simple_street_canyon, device=device)
    scene.tx_array = rt.PlanarArray(1, 1, device=device)
    pair = rt.PlanarArray(1, 2, device=device)
    scene.set_transmitters(
        [[-32., 0., 12.], [-23., 12., 8.], [26., 0., 6.], [23., -22., 11.]],
        names=["a", "b", "c", "d"], arrays=[pair, None, pair, None],
        powers_dbm=[30., 28., 33., 20.],
    )
    weights = {"d": torch.ones(1), "a": torch.tensor([1., 1j]) / math.sqrt(2),
               "b": torch.ones(1), "c": torch.tensor([1., 1.]) / math.sqrt(2)}
    return scene, weights


def _solve(scene, weights, **kwargs):
    return rt.RadioMapSolver()(
        scene, center=[0., 0., 1.5], size=[80., 48.], cell_size=[4., 4.],
        max_depth=0, precoding_vec=weights, **kwargs,
    )


def _compare(full, summary):
    assert isinstance(summary, rt.CoverageMap)
    assert summary.tx_names == full.tx_names
    torch.testing.assert_close(summary.tx_positions, full.tx_positions)
    torch.testing.assert_close(summary.cell_centers, full.cell_centers)
    torch.testing.assert_close(summary.cell_ind, full.cell_ind)
    best, row = full.rss.max(0)
    others = full.rss.scatter(0, row[None], 0.).sum(0)
    for actual, expected in ((summary.rss, best), (summary.interference, others),
                             (summary.sinr, full.sinr.max(0).values)):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-14)
    assert not summary.sinr.requires_grad


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_mixed_arrays_match_individual_runs_and_reuse_bvh(device):
    scene, weights = _mixed(device)
    bvh = scene.bvh
    full = _solve(scene, weights)
    assert full.tx_names == ("a", "b", "c", "d")
    for i, (name, tx) in enumerate(scene.transmitters.items()):
        with scene.temporary_transmitters(
            names=name, positions=tx.position[None], powers_dbm=tx.power_dbm,
            arrays=tx.array, replace=True,
        ):
            solo = _solve(scene, weights[name])
            torch.testing.assert_close(full.rss[i], solo.rss[0], rtol=2e-5, atol=1e-14)
    assert scene.bvh is bvh
    for size in (1, 3):
        summary = _solve(scene, weights, tx_batch_size=size, cell_batch_size=37, output="coverage")
        _compare(full, summary)
    changed = full.with_tx_powers_dbm({"b": -torch.inf, "a": 10.})
    with scene.temporary_transmitters(["a", "b"], powers_dbm=[10., -torch.inf]):
        _compare(changed, _solve(scene, weights, output="coverage"))
    assert scene.bvh is bvh


def test_named_beams_keep_gradients_across_noncontiguous_groups():
    scene, weights = _mixed("cpu")
    for beam in weights.values():
        beam.requires_grad_()
    def run(**options):
        y = _solve(scene, weights, **options).rss.sum() * 1e6
        return torch.autograd.grad(y, tuple(weights.values()))

    for a, b in zip(run(), run(tx_batch_size=1, cell_batch_size=13), strict=True):
        assert a.abs().max() > 0
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


def test_streaming_matches_official_fixture_without_allocating_tx_layers(monkeypatch):
    data = load("rt/multi_tx.npz")
    scene = rt.Scene()
    scene.frequency, scene.temperature, scene.bandwidth = 3.5e9, 290., 20e6
    scene.set_transmitters(data["positions"], powers_dbm=data["powers_dbm"], arrays=rt.PlanarArray(1, 1))

    def no_dense(self):
        pytest.fail("streaming solve requested the full path gain tensor")

    monkeypatch.setattr(rt.RadioMap, "path_gain", property(no_dense))
    m = rt.RadioMapSolver()(scene, center=[0., 0., 1.5], size=[24., 16.], cell_size=[4., 4.],
                             max_depth=0, tx_batch_size=2, cell_batch_size=5, output="coverage")
    torch.testing.assert_close(m.cell_ind, torch.from_numpy(data["association"]))
    torch.testing.assert_close(m.rss, torch.from_numpy(data["strongest"]), rtol=.05, atol=0.)
    torch.testing.assert_close(m.sinr, torch.from_numpy(data["sinr"]).amax(0), rtol=.05, atol=0.)


def test_mesh_and_specular_coverage_match_full_maps():
    scene = rt.load_scene(rt.scenes.simple_reflector)
    scene.set_transmitters([[-.5, 0., 1.], [.5, 0., 1.]], arrays=[rt.PlanarArray(1, 2), rt.PlanarArray(1, 1)])
    weights = {"tx0": torch.tensor([1., 1j]), "tx1": torch.ones(1)}
    for options in (dict(max_depth=0, measurement_surface=next(iter(scene.objects.values()))),
                    dict(max_depth=1, center=[0., 0., .5], size=[2., 2.], cell_size=[.25, .25],
                         samples_per_tx=4097, refraction=False)):
        with torch.no_grad():
            full = rt.RadioMapSolver()(scene, precoding_vec=weights, **options)
        result = rt.RadioMapSolver()(scene, precoding_vec=weights, output="coverage", **options)
        _compare(full, result)


def test_network_refuses_invalid_or_unavailable_combinations():
    scene, weights = _mixed("cpu")
    for invalid in ({}, {**weights, "b": torch.ones(3)}, {**weights, "z": torch.ones(2)}, torch.ones(2)):
        with pytest.raises(ValueError, match="precoding_vec"):
            _solve(scene, invalid)
    for options in (dict(cell_batch_size=0), dict(output="invalid"), dict(distributed=True)):
        with pytest.raises(ValueError):
            _solve(scene, weights, **options)
    if not torch.distributed.is_initialized():
        with pytest.raises(RuntimeError, match="process group"):
            _solve(scene, weights, distributed=True, output="coverage")
    scene.rx_array = scene.tx_array
    scene.add(rt.Receiver("rx", [0., 0., 1.]))
    for solver in (rt.PathSolver(), RCSSolver()):
        with pytest.raises(NotImplementedError, match="Per-site"):
            solver(scene)
    scene.tx_array = rt.PlanarArray(1, 1, polarization="VH")
    with pytest.raises(NotImplementedError, match="single-polarized"):
        rt.RadioMapSolver()(scene, precoding_vec=weights, max_depth=1, refraction=False)

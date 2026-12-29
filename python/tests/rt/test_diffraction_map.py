"""First-order planar UTD power against dual-polarized Sionna RT path conventions."""

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt

OPTIONS = dict(center=[10., 5., 1.5], size=[4., 3.], cell_size=[1., 1.], max_depth=1,
               los=False, specular_reflection=False, refraction=False, diffraction=True)


def _network(device):
    net = rt.Network.from_scene(rt.scenes.simple_wedge, device=device)
    net.scene.tx_array = rt.PlanarArray(1, 2, pattern="iso", polarization="VH", device=device)
    net.add_sites([[-10., -10., 1.], [-2., 5., -1.]])
    return net


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_cell_center_beams_match_dual_polarized_paths(device):
    scene = _network(device).scene
    scene.rx_array = rt.PlanarArray(1, 1, pattern="iso", polarization="VH", device=device)
    beam = torch.tensor([.3j, -.2, .6, .1 + .2j], device=device, requires_grad=True)
    grid = rt.RadioMapSolver()(scene, precoding_vec=beam, **OPTIONS)
    for i, pos in enumerate(grid.cell_centers.reshape(-1, 3)):
        scene.add(rt.Receiver(f"r{i}", pos, device=device))
    paths = rt.PathSolver()(scene, diffraction=True, max_depth=1, los=False,
                            specular_reflection=False, refraction=False)
    power = (paths.a_complex * beam[None, None, None, :, None]).sum(3).abs().square().sum((1, 3))
    torch.testing.assert_close(grid.path_gain.flatten(1), power.T, rtol=5e-4, atol=1e-16)
    grid.path_gain.sum().backward()
    assert beam.grad.isfinite().all() and beam.grad.norm() > 0


def test_streaming_los_and_diffraction_keep_prepared_geometry():
    net = _network("cpu")
    options = OPTIONS | dict(los=True, edge_diffraction=True, cell_batch_size=3, tx_batch_size=1)
    sweep = net.prepare("site0", **options)
    pos = [-11., -7., 2.]
    net.sites["site0"].update(position=pos)
    full = rt.RadioMapSolver()(net.scene, **options)
    tiled = net.coverage(**options)
    torch.testing.assert_close(tiled.rss, full.rss.max(0).values, atol=1e-16, rtol=1e-5)
    torch.testing.assert_close(tiled.interference, full.rss.min(0).values, atol=1e-16, rtol=1e-5)
    net.scene.get("wedge").position = [100., 100., 100.]
    edited = sweep.solve(positions={"site0": pos})
    for key in ("rss", "sinr", "cell_ind", "interference"):
        torch.testing.assert_close(getattr(edited, key), getattr(tiled, key), atol=1e-16, rtol=2e-5)


def test_empty_geometry_and_invalid_options():
    scene = rt.Scene()
    scene.tx_array = rt.PlanarArray(1, 1)
    scene.add(rt.Transmitter("a", [0., 0., 1.]))
    assert not rt.RadioMapSolver()(scene, **OPTIONS).path_gain.any()
    with pytest.raises(ValueError, match="requires diffraction"):
        rt.RadioMapSolver()(scene, edge_diffraction=True)
    with pytest.raises(TypeError, match="bool"):
        rt.RadioMapSolver()(scene, diffraction=1)

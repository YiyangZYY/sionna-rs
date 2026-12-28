"""Check the independent strip reference at grid boundaries and partial strips."""

from pathlib import Path
import runpy

import pytest
import torch

import sionna_rs.rt as rt


benchmark = runpy.run_path(str(Path(__file__).resolve().parents[3] / "bench/rt/network.py"))


@pytest.mark.parametrize("rows", [1, 3, 8])
def test_strips_match_full_grid(rows):
    scene = rt.load_scene(rt.scenes.simple_street_canyon)
    scene.tx_array = rt.PlanarArray(1, 2)
    scene.set_transmitters([[-40., 2., 12.], [0., -3., 6.], [35., 6., 9.]])
    solver = rt.RadioMapSolver()
    options = dict(max_depth=0, precoding_vec=torch.tensor([1., 1j]), tx_batch_size=2)
    full = solver(scene, center=[0., 0., 1.5], size=[128., 128.], cell_size=[16., 16.], **options)
    expected = benchmark["_dense_metrics"](full, scene.thermal_noise_power)
    centers = []

    def capture(*args, **kwargs):
        grid = solver(*args, **kwargs)
        centers.append(grid.cell_centers)
        return grid

    actual = benchmark["_strip_metrics"](capture, scene, 8, rows, **options)
    torch.testing.assert_close(torch.cat(centers), full.cell_centers, rtol=0., atol=0.)
    torch.testing.assert_close(actual[0], expected[0], rtol=0., atol=0.)
    torch.testing.assert_close(actual[1:], expected[1:], rtol=2e-5, atol=1e-14)


@pytest.mark.parametrize("side, rows", [(7, 3), (8, 0), (8, 9)])
def test_invalid_strips_fail_before_solving(side, rows):
    with pytest.raises(ValueError, match="power-of-two"):
        benchmark["_strip_metrics"](None, None, side, rows)

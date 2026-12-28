"""Exercise Matplotlib scene previews against RT map and path coordinates."""

import io

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, QuadMesh
import numpy as np
import pytest
import torch

import sionna_rs.rt as rt


@pytest.fixture(autouse=True)
def no_window(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: pytest.fail("preview called show"))
    yield
    plt.close("all")


def _scene():
    scene = rt.load_scene(rt.scenes.simple_reflector)
    scene.tx_array = scene.rx_array = rt.PlanarArray(1, 1)
    scene.set_transmitters([[-.5, 0, 1], [.5, 0, 1]], names=["left", "right"])
    scene.add(rt.Receiver("mobile", [0, .25, 1]))
    return scene


@pytest.mark.parametrize("output", ["full", "coverage"])
def test_rotated_grid_and_mpl_overlay(output):
    scene = _scene()
    grid = rt.RadioMapSolver()(scene, center=[.2, .3, .5], orientation=[.8, .1, 0.],
                               size=[2., 1.], cell_size=[.25, 1.], max_depth=0, output=output)
    fig, (ax, other) = plt.subplots(1, 2)
    track, = ax.plot([0, 1], [0, 2])
    ax.set_xlabel("Easting")
    result = scene.preview(ax, radio_map=grid, cmap="magma", vmin=-80, vmax=-15,
                           show_labels=True, show_geometry=False)
    assert result is ax and track in ax.lines and ax.get_xlabel() == "Easting"
    assert len(plt.get_fignums()) == 1 and not other.has_data()
    layer = ax.collections[0]
    assert isinstance(layer, QuadMesh)
    edges = layer.get_coordinates()
    centers = (edges[:-1, :-1] + edges[1:, 1:]) / 2
    np.testing.assert_allclose(centers, grid.cell_centers[..., :2], atol=1e-6)
    expected = grid.transmitter_radio_map("rss").log10() * 10 + 30
    np.testing.assert_allclose(layer.get_array().reshape(expected.shape), expected, atol=1e-5)
    assert layer.get_clim() == (-80., -15.) and layer.cmap.name == "magma"
    assert fig.axes[-1].get_ylabel() == "RSS [dBm]"
    assert [a.get_text() for a in ax.texts] == ["left", "right", "mobile"]
    scene.preview(other, radio_map=grid, metric="association", colorbar=False)
    assert len(fig.axes) == 3
    fig.savefig(io.BytesIO(), format="png")


def test_paths_and_devices_in_2d_and_3d():
    scene = _scene()
    paths = rt.PathSolver()(scene, max_depth=1, samples_per_src=4096, refraction=False)
    ax = scene.preview(paths=paths, show_geometry=False)
    lines = [artist for artist in ax.collections if isinstance(artist, LineCollection)]
    assert len(lines) == 2
    np.testing.assert_allclose(lines[0].get_segments()[0][[0, -1]], [[-.5, 0], [0, .25]])
    three = scene.preview(paths=paths, projection="3d", show_labels=True)
    assert three.name == "3d"
    three.figure.canvas.draw()
    street = rt.load_scene(rt.scenes.simple_street_canyon)
    street.preview(ax=three)
    assert three.get_zlim()[1] >= max(float(o.bounding_box()[1][2]) for o in street.objects.values())


def test_per_site_mesh_and_muted_map():
    scene = _scene()
    grid = rt.RadioMapSolver()(scene, measurement_surface=next(iter(scene.objects.values())), max_depth=0)
    ax = scene.preview(radio_map=grid, metric="sinr", tx="left", show_geometry=False)
    assert ax.figure.axes[-1].get_ylabel() == "SINR [dB]"
    assert ax.collections[0].get_array().size == grid.cell_ind.numel()
    grid = grid.with_tx_powers_dbm({"left": -torch.inf, "right": -torch.inf})
    muted = scene.preview(radio_map=grid, show_devices=False, show_geometry=False)
    assert muted.collections[0].get_array().count() == 0
    muted.figure.canvas.draw()


def test_invalid_options_and_stale_map_fail_before_drawing():
    scene = _scene()
    _, ax = plt.subplots()
    grid = rt.RadioMapSolver()(scene, max_depth=0, output="coverage")
    for options in (dict(projection="3d"), dict(vmin=5, vmax=1), dict(tx="left"),
                    dict(metric="path_gain"), dict(metric="association", tx=0)):
        with pytest.raises(ValueError):
            scene.preview(ax, radio_map=grid, **options)
    scene.update_transmitters("left", positions=[2., 0., 1.])
    with pytest.raises(ValueError, match="positions"):
        scene.preview(ax, radio_map=grid)
    assert not ax.has_data()

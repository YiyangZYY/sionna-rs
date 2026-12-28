"""Verify the 3D geometry and read exported Rerun layers back without a GUI."""

import sys

import numpy as np
import pytest
import torch

import sionna_rs.rt as rt
from sionna_rs.rt.visualization import save_rrd
from sionna_rs.rt.visualization.coverage import color_scale, select_coverage
from sionna_rs.rt.visualization.geometry import path_strips


def _scene():
    scene = rt.load_scene(rt.scenes.simple_reflector, device="cpu")
    scene.tx_array = scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(rt.Transmitter("west/1", position=[-0.6, 0, 1]))
    scene.add(rt.Transmitter("east", position=[0.6, 0, 1]))
    scene.add(rt.Receiver("mobile", position=[0, 0.25, 1]))
    return scene


def _map(scene):
    return rt.RadioMapSolver()(scene, center=[0, 0, 0.5], size=[4, 2], cell_size=[1, 1], max_depth=0)


def test_paths_skip_padding_and_handle_zero_depth():
    scene = _scene()
    tx = _map(scene).tx_positions.numpy()
    rx = np.array([[0, 0.25, 1]])
    paths = rt.PathSolver()(scene, max_depth=0)
    paths.valid[0, 0, 0] = False
    (index, strips), = path_strips(paths, tx, rx)
    assert index == 1
    np.testing.assert_allclose(strips, [[tx[1], rx[0]]])


def test_reject_stale_transmitters(tmp_path):
    scene = _scene()
    radio_map = _map(scene)
    target = tmp_path / "scene.rrd"
    scene.transmitters["east"].position = [2, 2, 2]
    with pytest.raises(ValueError, match="positions"):
        save_rrd(scene, target, radio_map=radio_map)
    scene.remove("east")
    with pytest.raises(ValueError, match="names"):
        save_rrd(scene, target, radio_map=radio_map)
    assert not target.exists()


@pytest.mark.parametrize("xyz,size", [
    ([[0, 1]], 1), ([[0, 1, np.nan]], 1), ([[0, 1, 2]], -1), (None, 1), ([[0, 1, 2]], None),
])
def test_bad_voxels_fail_before_creating_file(tmp_path, xyz, size):
    target = tmp_path / "voxels.rrd"
    with pytest.raises(ValueError, match="voxel"):
        save_rrd(_scene(), target, voxel_centers=xyz, voxel_size=size)
    assert not target.exists()


def test_missing_viewer_dependency(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "rerun", None)
    with pytest.raises(ImportError, match="viz extra"):
        save_rrd(_scene(), tmp_path / "scene.rrd")


@pytest.mark.parametrize("options", [
    {"tx": "absent"}, {"tx": -1}, {"metric": "invalid"}, {"value_range": (-20, -80)},
    {"value_range": (0, np.inf)}, {"value_range": (2, 2)},
])
def test_bad_numeric_options_preserve_recording(tmp_path, options):
    path = tmp_path / "scene.rrd"
    path.write_bytes(b"previous")
    scene = _scene()
    with pytest.raises(ValueError):
        save_rrd(scene, path, radio_map=_map(scene), **options)
    assert path.read_bytes() == b"previous"


def test_coverage_needs_map(tmp_path):
    with pytest.raises(ValueError, match="radio_map"):
        save_rrd(_scene(), tmp_path / "scene.rrd", metric="sinr")


def test_coverage_db_units_zero_mask_and_constant_color():
    rm = _map(_scene()).with_tx_powers_dbm({"west/1": 20.0, "east": -np.inf})
    rm.path_gain[0].fill_(1e-4)
    rm.path_gain[0, 0, 0] = 0.0
    power = select_coverage(rm, None, "west/1", None)
    assert power.metric == "rss" and power.unit == "dBm"
    assert power.mask.tolist() == [False] + [True] * 7
    np.testing.assert_allclose(power.values, -20)
    assert power.limits == pytest.approx((-20.5, -19.5))
    rgb, legend = color_scale(power)
    assert np.unique(rgb, axis=0).shape == (1, 3)
    assert legend.ndim == 3
    assert not select_coverage(rm, "rss", 1, None).mask.any()
    np.testing.assert_allclose(select_coverage(rm, "path_gain", 0, None).values, -40)
    np.testing.assert_allclose(select_coverage(rm, "rss", None, None).values, -20)


def test_color_limits_clip_only_colors():
    rm = _map(_scene())
    rm.path_gain[0, 0] = torch.tensor([1e-8, 1e-7, 1e-4, 1e-3])
    coverage = select_coverage(rm, "path_gain", 0, (-60, -50))
    colors, _ = color_scale(coverage)
    np.testing.assert_allclose(coverage.values[:4], [-80, -70, -40, -30])
    np.testing.assert_array_equal(colors[0], colors[1])
    np.testing.assert_array_equal(colors[2], colors[3])
    assert not np.array_equal(colors[0], colors[2])


def test_muted_rrd_identifies_empty_layer(tmp_path):
    pytest.importorskip("rerun")
    from rerun.chunk import RrdReader

    scene = _scene()
    rm = _map(scene).with_tx_powers_dbm({"east": -np.inf})
    path = save_rrd(scene, tmp_path / "muted.rrd", radio_map=rm, tx=1)
    data = {c.entity_path: c.to_record_batch().to_pydict() for c in RrdReader(path).stream()}
    assert "/world/coverage/tx/east/rss" not in data
    assert data["/legend/tx/east/rss"]["TextDocument:text"][0] == ["No covered cells"]


@pytest.mark.parametrize("metric,tx,key", [
    ("path_gain", 0, "path_gain_dB"), ("rss", "west/1", "rss_dBm"), ("sinr", "west/1", "sinr_dB"),
])
def test_numeric_rrd_roundtrip(tmp_path, metric, tx, key):
    pytest.importorskip("rerun")
    from rerun.chunk import RrdReader

    scene = _scene()
    rm = _map(scene)
    path = save_rrd(scene, tmp_path / "coverage.rrd", radio_map=rm, metric=metric, tx=tx,
                    value_range=(-200, 50))
    data = {c.entity_path: c.to_record_batch().to_pydict() for c in RrdReader(path).stream()}
    row = data[rf"/world/coverage/tx/west\/1/{metric}"]
    linear = getattr(rm, metric)[0].flatten().double().numpy()
    expected = 10 * np.log10(linear) + (30 if metric == "rss" else 0)
    np.testing.assert_allclose(row[key][0], expected)
    np.testing.assert_allclose(row["Points3D:positions"][0], rm.cell_centers.reshape(-1, 3))
    assert len(set(row["Points3D:colors"][0])) > 1
    assert "Image:buffer" in data[rf"/legend/tx/west\/1/{metric}"]
    assert "/world/serving_tx" not in data


def test_rrd_roundtrip(tmp_path):
    pytest.importorskip("rerun")
    from rerun.chunk import RrdReader

    scene = _scene()
    radio_map = _map(scene)
    paths = rt.PathSolver()(scene, max_depth=1, samples_per_src=4096, refraction=False)
    xyz = torch.tensor([[0, 0, 0], [0, 1, 0]])
    target = save_rrd(scene, tmp_path / "map.rrd", radio_map=radio_map, paths=paths,
                      voxel_centers=xyz, voxel_size=0.25)
    reader = RrdReader(target)
    assert len(reader.recordings()) == 1
    reader.store()  # Requires a complete footer.
    data = {c.entity_path: c.to_record_batch().to_pydict() for c in reader.stream()}
    tx = data["/world/tx"]
    assert tx["Points3D:labels"][0] == ["west/1", "east"]
    west, east = tx["Points3D:colors"][0]
    assert west != east
    cells = data["/world/serving_tx"]
    assert cells["Points3D:colors"][0] == [west, west, east, east] * 2
    np.testing.assert_allclose(cells["Points3D:positions"][0], radio_map.cell_centers.reshape(-1, 3))
    mesh = data["/world/mesh/reflector"]
    assert len(mesh["Mesh3D:triangle_indices"][0]) == 2
    lines = data[r"/world/paths/west\/1"]
    assert lines["LineStrips3D:colors"][0] == [west]
    reflection, = [strip for strip in lines["LineStrips3D:strips"][0] if len(strip) == 3]
    np.testing.assert_allclose(reflection, [[-0.6, 0, 1], [-0.3, 0.125, 0], [0, 0.25, 1]], atol=1e-6)
    np.testing.assert_allclose(data["/world/voxels"]["Boxes3D:centers"][0], xyz)
    assert data["/world/voxels"]["Boxes3D:half_sizes"][0] == [[0.125] * 3]

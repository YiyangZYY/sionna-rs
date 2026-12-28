"""Verify the 3D geometry and read exported Rerun layers back without a GUI."""

import sys

import numpy as np
import pytest
import torch

import sionna_rs.rt as rt
from sionna_rs.rt.visualization import save_rrd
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

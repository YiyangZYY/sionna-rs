"""Conservative mirror search against flat image-method enumeration."""

from dataclasses import fields

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt
from sionna_rs.rt.utils import reflected_wedges as rw
from sionna_rs.rt.utils.wedges import wedges


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_spatial_search_keeps_order_and_reuses_index(device, monkeypatch):
    scene = rt.load_scene(rt.scenes.box_knife, merge_shapes=False, device=device)
    w = wedges(scene)
    planes = rw._planes(scene)
    targets = [[-4., 1., 3.], [-3., -1., 4.]]
    sources = [[4., 1., 4.], [3., -2., 3.]]
    monkeypatch.setattr(rw, "_TREE_THRESHOLD", 10**6)
    reference = [rw.reflected_diffraction_paths(scene, source, targets, geometry=w, planes=planes)
                 for source in sources]
    assert sum(len(p.target) for p in reference) == 38
    monkeypatch.setattr(rw, "_TREE_THRESHOLD", 1)
    monkeypatch.setattr(rw, "_PAIR_BATCH", 9)
    tree = w._edge_tree
    for source, expected in zip(sources, reference, strict=True):
        result = rw.reflected_diffraction_paths(scene, source, targets, geometry=w, planes=planes)
        assert w._edge_tree is tree
        for field in fields(result):
            torch.testing.assert_close(getattr(result, field.name), getattr(expected, field.name),
                                       atol=0., rtol=0.)
        groups = list(rw._path_batches(scene, source, targets, w, planes, stream=True))
        assert all(0 < len(g.target) <= 9 for g in groups)
        assert sum(len(g.target) for g in groups) == len(result.target)


def test_spatial_culling_and_tiled_map_agree_with_flat_search(monkeypatch):
    scene = rt.load_scene(rt.scenes.simple_street_canyon_with_cars, merge_shapes=False)
    scene.tx_array = rt.PlanarArray(1, 1)
    scene.set_transmitters([[-21., 2., 10.]])
    opts = dict(center=[-.5, 0., 1.5], size=[8., 4.], cell_size=[1., 4.], max_depth=2,
                reflection_model="jones", los=False, specular_reflection=True, samples_per_tx=0,
                diffraction=True, reflected_diffraction=True, refraction=False)
    solver = rt.RadioMapSolver()
    original = rw._visible
    counts = []

    def count(scene, w, table, rows, source, targets):
        counts.append(len(rows))
        return original(scene, w, table, rows, source, targets)

    monkeypatch.setattr(rw, "_visible", count)
    with torch.no_grad():
        result = solver(scene, **opts)
        pruned = sum(counts)
        counts.clear()
        monkeypatch.setattr(rw, "_TREE_THRESHOLD", 10**6)
        reference = solver(scene, cell_batch_size=1, **opts)
    assert 0 < pruned < sum(counts)
    torch.testing.assert_close(result.path_gain, reference.path_gain, rtol=1e-5, atol=0.)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_street_search_dispatch_keeps_tiled_map_equivalence(device, monkeypatch):
    scene = rt.load_scene(rt.scenes.simple_street_canyon_with_cars, merge_shapes=False, device=device)
    w = wedges(scene)
    planes = rw._planes(scene)
    assert rw._use_tree(w, planes) == (device == "cpu")
    scene.tx_array = rt.PlanarArray(1, 1, device=device)
    scene.set_transmitters([[-21., 2., 10.]])
    opts = dict(center=[-.5, 0., 1.5], size=[8., 4.], cell_size=[1., 4.], max_depth=2,
                reflection_model="jones", los=False, samples_per_tx=0, diffraction=True,
                reflected_diffraction=True, refraction=False)
    with torch.no_grad():
        solver = rt.RadioMapSolver()
        default = solver(scene, **opts)
        monkeypatch.setattr(rw, "_TREE_THRESHOLD", 0 if device == "cuda" else 10**6)
        alternate = solver(scene, **opts)
    torch.testing.assert_close(default.path_gain, alternate.path_gain, rtol=1e-5, atol=0.)

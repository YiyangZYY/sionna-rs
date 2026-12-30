"""Check finite-mirror culling against exhaustive Sionna RT image candidates."""

from dataclasses import fields

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt
from sionna_rs.rt.utils import reflected_wedges as rw
from sionna_rs.rt.utils.wedges import wedges


def _exhaustive(w, table, source, targets):
    """Original [target, order, wedge, plane] loop, still bounded in memory."""
    total = 2 * len(targets) * len(w.length) * len(table.equations)
    for start in range(0, total, rw._PAIR_BATCH):
        yield torch.arange(start, min(start + rw._PAIR_BATCH, total), device=source.device)


def _compare(scene, sources, targets, monkeypatch):
    geometry = wedges(scene)
    table = rw._planes(scene)
    closest, visible = scene.trace_closest, rw._visible

    def count_closest(origins, *args, **kwargs):
        calls[1] += len(origins)
        return closest(origins, *args, **kwargs)

    def count_candidates(scene, w, table, rows, source, targets):
        assert len(rows) <= rw._PAIR_BATCH
        calls[0] += len(rows)
        return visible(scene, w, table, rows, source, targets)

    def solve():
        return [rw.reflected_diffraction_paths(scene, source, targets, geometry=geometry,
                                                planes=table) for source in sources]

    monkeypatch.setattr(scene, "trace_closest", count_closest)
    monkeypatch.setattr(rw, "_visible", count_candidates)
    calls = [0, 0]
    actual = solve()
    reduced = calls.copy()

    # Disable both pruning stages. Keep the same BVH membership tests,
    # visibility tolerances and autograd reconstruction for the reference.
    def all_planes(table, plane, mirror, distance):
        return torch.ones_like(plane, dtype=torch.bool)

    monkeypatch.setattr(rw, "_candidate_batches", _exhaustive)
    monkeypatch.setattr(rw, "_inside_mirror", all_planes)
    calls = [0, 0]
    expected = solve()
    for result, reference in zip(actual, expected, strict=True):
        for field in fields(result):
            torch.testing.assert_close(getattr(result, field.name), getattr(reference, field.name),
                                       rtol=0., atol=0.)
    return sum(len(p.target) for p in actual), reduced, calls


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_box_knife_preserves_both_orders_across_small_batches(device, monkeypatch):
    scene = rt.load_scene(rt.scenes.box_knife, merge_shapes=False, device=device)
    # Force several wedge-plane tiles per link, even in this small scene.
    monkeypatch.setattr(rw, "_PAIR_BATCH", 11)
    paths, reduced, full = _compare(scene, [[4, 1, 4], [3, -2, 3]],
                                   [[-4, 1, 3], [-3, -1, 4]], monkeypatch)
    assert paths == 38
    assert reduced[0] < full[0]


def test_street_canyon_reduces_mirror_queries(monkeypatch):
    scene = rt.load_scene(rt.scenes.simple_street_canyon_with_cars, merge_shapes=False)
    targets = [[x, y, 1.5] for x in range(-8, 8, 2) for y in (-2, 2)]
    paths, reduced, full = _compare(scene, [[-21, 2, 10]], targets, monkeypatch)
    assert paths > 0
    assert reduced[0] < full[0] // 2
    assert reduced[1] < full[1] // 2


def test_disjoint_faces_on_one_plane_keep_both_extremes(monkeypatch):
    scene = rt.load_scene(rt.scenes.simple_wedge)
    # Two finite panels at opposite ends of one plane. The analytic
    # reflection for the first link falls on a corner of the first panel.
    for i, x in enumerate((-2.0625, -20.)):
        scene.add(rt.SceneObject(
            f"panel{i}", vertices=[[x, -2.75, -5.], [x - 1., -2.75, -5.], [x, -3.75, -5.]],
            faces=[[0, 1, 2]],
        ))
    table = rw._planes(scene)
    floor = table.equations[:, 2] == 1.
    assert table.lower[floor].tolist() == [[-21., -3.75, -5.]]
    assert table.upper[floor].tolist() == [[-2.0625, -2.75, -5.]]
    paths, _, _ = _compare(scene, [[-6., -8., 2.]], [[4., 3., 4.]], monkeypatch)
    assert paths == 1

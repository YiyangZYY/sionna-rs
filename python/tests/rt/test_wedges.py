"""Wedge geometry, including the lit-region cases in Sionna RT 2.2.1's test_image_method."""

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt
from sionna_rs.rt.utils import wedges as geometry
from sionna_rs.rt.utils.wedges import diffraction_paths, wedges


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_simple_wedge_includes_illuminated_targets(device):
    scene = rt.load_scene(rt.scenes.simple_wedge, device=device)
    w = wedges(scene)
    assert w.length.tolist() == [30.]
    assert w.object_id.tolist() == [scene.get("wedge").object_id]
    assert w.origin.tolist() == [[0., 0., 15.]]
    assert w.edge.tolist() == [[0., 0., -1.]]
    assert w.n0.tolist() == [[-1., 0., 0.]]
    assert w.nn.tolist() == [[0., 1., 0.]]
    assert len(wedges(scene, edge_diffraction=True).length) == 7
    targets = [[10., 5., 0.], [-15., -2., 0.], [9., 10., 0.]]
    paths = diffraction_paths(scene, [-10., -10., 0.], targets, geometry=w)
    assert paths.target.tolist() == [0, 1, 2]
    assert paths.target.dtype == paths.object_id.dtype == torch.int64
    assert paths.point.device == scene.get("wedge").world_vertices().device
    assert paths.point.shape == (3, 3)
    assert not paths.point.any()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_sionna_screen_eight_paths_reuse_geometry(device, monkeypatch):
    scene = rt.load_scene(rt.scenes.box_one_screen, device=device)
    sources = [[-2., 2., 2.], [2., 2., 4.]]
    targets = [[-2., -2., 1.], [2., -2., 3.]]
    assert not len(diffraction_paths(scene, sources[0], targets).target)
    screen = wedges(scene, edge_diffraction=True)
    monkeypatch.setattr(geometry, "wedges", lambda *a, **kw: pytest.fail("geometry rebuilt"))
    monkeypatch.setattr(geometry, "_PAIR_BATCH", 3)
    original = scene.trace_occluded

    def bounded(origins, *args, **kwargs):
        assert len(origins) <= 3
        return original(origins, *args, **kwargs)

    monkeypatch.setattr(scene, "trace_occluded", bounded)
    for source in sources:
        result = diffraction_paths(scene, source, targets, geometry=screen)
        assert result.target.tolist() == [0, 0, 1, 1]
        assert result.object_id.tolist() == [scene.get("screen").object_id] * 4
        torch.testing.assert_close(result.n0, -result.nn)
        torch.testing.assert_close(result.point[:, 1].abs(), result.point.new_full((4,), 3.))


def test_swap_reciprocity_keller_cone_and_position_gradients():
    scene = rt.load_scene(rt.scenes.simple_wedge, dtype=torch.float64)
    source = torch.tensor([-3., -4., -2.], dtype=scene.dtype, requires_grad=True)
    target = torch.tensor([6., 8., 7.], dtype=scene.dtype, requires_grad=True)
    path = diffraction_paths(scene, source, target[None])
    reverse = diffraction_paths(scene, target, source[None])
    torch.testing.assert_close(path.point, source.new_tensor([[0., 0., 1.]]))
    torch.testing.assert_close(reverse.point, path.point)
    torch.testing.assert_close(reverse.n0, path.nn)
    torch.testing.assert_close(reverse.nn, path.n0)
    torch.testing.assert_close(reverse.edge, -path.edge)
    incoming = torch.nn.functional.normalize(path.point - source)
    outgoing = torch.nn.functional.normalize(target - path.point)
    torch.testing.assert_close((incoming * path.edge).sum(), (outgoing * path.edge).sum())
    path.point[:, 2].sum().backward()
    assert source.grad[2].item() == pytest.approx(2. / 3.)
    assert target.grad[2].item() == pytest.approx(1. / 3.)


def test_reject_axis_endpoints_and_wedge_interior():
    scene = rt.load_scene(rt.scenes.simple_wedge)
    source = [-3., -4., 0.]
    target = [3., 4., 0.]
    for invalid in ([0., 0., 1.], [3., -4., 0.], [3., 4., 30.], [3., 4., -31.]):
        assert not len(diffraction_paths(scene, source, [invalid]).target)
        assert not len(diffraction_paths(scene, invalid, [target]).target)
    assert diffraction_paths(scene, source, torch.empty(0, 3)).point.shape == (0, 3)
    assert diffraction_paths(rt.Scene(), source, [target]).target.shape == (0,)


def test_blocker_on_either_segment():
    scene = rt.load_scene(rt.scenes.simple_wedge)
    source, target = [-2., -2., 0.], [2., 2., 0.]
    assert len(diffraction_paths(scene, source, [target]).target) == 1
    scene.add(rt.SceneObject("block", vertices=[[-1., -2., -1.], [-1., 0., -1.], [-1., -1., 1.]],
                             faces=[[0, 1, 2]]))
    assert not len(diffraction_paths(scene, source, [target]).target)
    assert not len(diffraction_paths(scene, target, [source]).target)


def test_flat_seam_with_split_vertices_and_collapsed_face():
    scene = rt.Scene()
    scene.add(rt.SceneObject(
        "panel", vertices=[[0., 0., 0.], [1., 0., 0.], [1., 1., 0.],
                           [0., 0., 0.], [1., 1., 0.], [0., 1., 0.]],
        faces=[[0, 1, 2], [3, 4, 5], [0, 0, 1]], object_id=43,
    ))
    assert not len(wedges(scene).length)
    rim = wedges(scene, edge_diffraction=True)
    assert rim.length.tolist() == [1.] * 4
    assert rim.object_id.tolist() == [43] * 4

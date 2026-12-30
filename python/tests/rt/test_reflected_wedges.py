"""Analytic image-method checks for one mirror and one finite wedge."""

import math

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt
from sionna_rs.rt.utils import reflected_wedges
from sionna_rs.rt.utils.reflected_wedges import reflected_diffraction_paths
from sionna_rs.rt.utils.wedges import wedges

_TX = [-6., -8., 2.]
_RX = [4., 3., 4.]
_MIRROR = [-2.0625, -2.75, -5.]
_EDGE = [0., 0., -4. / 3.]


def _scene(device="cpu", *, offset=0., dtype=torch.float32):
    scene = rt.load_scene(rt.scenes.simple_wedge, device=device, dtype=dtype)
    # The analytic hit lies on the seam of two oppositely wound triangles.
    x, y, z = _MIRROR
    x += offset
    scene.add(rt.SceneObject(
        "mirror", vertices=[[x - 1, y - 1, z], [x + 1, y - 1, z],
                            [x + 1, y + 1, z], [x - 1, y + 1, z]],
        faces=[[0, 1, 2], [0, 3, 2]], device=device, dtype=dtype,
    ))
    return scene


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_reflected_diffraction_analytic_and_reverse(device):
    scene = _scene(device)
    geom = wedges(scene)
    # TX image z=-12. Perpendicular distances of TX and RX to the edge
    # are 10 and 5, so z_D=-12+16*(10/15) and the total length is sqrt(481).
    path = reflected_diffraction_paths(scene, _TX, [_RX], geometry=geom)
    reverse = reflected_diffraction_paths(scene, _RX, [_TX], geometry=geom)
    assert path.target.tolist() == [0]
    assert path.reflection_first.tolist() == [True]
    assert reverse.reflection_first.tolist() == [False]
    assert path.object_id.tolist() == [scene.get("wedge").object_id]
    assert path.reflection_object_id.tolist() == [scene.get("mirror").object_id]
    assert path.target.dtype == path.reflection_object_id.dtype == torch.long
    assert path.reflection_first.dtype == torch.bool
    assert path.point.device.type == device
    torch.testing.assert_close(path.point, path.point.new_tensor([_EDGE]))
    torch.testing.assert_close(path.reflection_point, path.point.new_tensor([_MIRROR]))
    torch.testing.assert_close(path.reflection_normal, path.point.new_tensor([[0., 0., 1.]]))
    torch.testing.assert_close(path.point, reverse.point)
    torch.testing.assert_close(path.reflection_point, reverse.reflection_point)
    torch.testing.assert_close(path.reflection_normal, reverse.reflection_normal)
    torch.testing.assert_close(path.n0, reverse.nn)
    torch.testing.assert_close(path.nn, reverse.n0)
    torch.testing.assert_close(path.edge, -reverse.edge)
    vertices = torch.cat((path.point.new_tensor([_TX]), path.reflection_point,
                          path.point, path.point.new_tensor([_RX])))
    length = vertices.diff(dim=0).norm(dim=-1)
    assert length[:2].sum().item() == pytest.approx(2 * math.sqrt(481.) / 3)
    assert length[2].item() == pytest.approx(math.sqrt(481.) / 3)


def test_reflection_stationarity_preserves_endpoint_gradients():
    scene = _scene(dtype=torch.float64)
    source = torch.tensor(_TX, dtype=scene.dtype, requires_grad=True)
    target = torch.tensor(_RX, dtype=scene.dtype, requires_grad=True)
    path = reflected_diffraction_paths(scene, source, target[None], geometry=wedges(scene))
    vertices = torch.cat((source[None], path.reflection_point, path.point, target[None]))
    segments = vertices.diff(dim=0)
    segments.norm(dim=-1).sum().backward()
    # At the stationary path the vertex displacements contribute no
    # first-order derivative to length. Only the endpoint terms remain.
    torch.testing.assert_close(source.grad, -segments[0] / segments[0].norm())
    torch.testing.assert_close(target.grad, segments[-1] / segments[-1].norm())


@pytest.mark.parametrize("segment", [0, 1, 2])
def test_blocker_on_each_physical_segment(segment):
    scene = _scene()
    vertices = torch.tensor([_TX, _MIRROR, _EDGE, _RX])
    x, y, z = vertices[segment:segment + 2].mean(0).tolist()
    scene.add(rt.SceneObject("blocker", vertices=[[x, y - .2, z - .2], [x, y + .2, z - .2],
                                                  [x, y, z + .2]], faces=[[0, 1, 2]]))
    geom = wedges(scene)
    for source, target in ((_TX, _RX), (_RX, _TX)):
        paths = reflected_diffraction_paths(scene, source, [target], geometry=geom)
        assert scene.get("mirror").object_id not in paths.reflection_object_id.tolist()


def test_finite_support_and_no_coplanar_self_reflection():
    for scene in (rt.Scene(), rt.load_scene(rt.scenes.simple_reflector),
                  rt.load_scene(rt.scenes.simple_wedge), _scene(offset=5.)):
        path = reflected_diffraction_paths(scene, _TX, [_RX], geometry=wedges(scene))
        assert not len(path.target)
        assert path.reflection_point.shape == (0, 3)


def test_chunking_preserves_target_order(monkeypatch):
    scene = _scene()
    geom = wedges(scene)
    targets = [_RX, [0., 0., 0.], _RX, _RX]
    planes = reflected_wedges._planes(scene)
    monkeypatch.setattr(reflected_wedges, "_planes", lambda _: pytest.fail("plane table rebuilt"))
    monkeypatch.setattr(reflected_wedges, "_PAIR_BATCH", 2)
    original = scene.trace_closest

    def bounded(origins, *args, **kwargs):
        assert len(origins) <= 2
        return original(origins, *args, **kwargs)

    monkeypatch.setattr(scene, "trace_closest", bounded)
    path = reflected_diffraction_paths(scene, _TX, targets, geometry=geom, planes=planes)
    assert path.target.tolist() == [0, 2, 3]


def test_wedge_face_depends_on_adjacent_vertex_for_each_order():
    scene = rt.load_scene(rt.scenes.simple_wedge)
    scene.add(rt.SceneObject(
        "panel", vertices=[[-5., 0., 0.], [-5., 3., 0.], [-5., 3., 6.], [-5., 0., 6.]],
        faces=[[0, 1, 2], [0, 2, 3]],
    ))
    # The transmitter sees the +Y face, while its image sees the -X face.
    paths = reflected_diffraction_paths(scene, [3., 4., 2.], [_RX], geometry=wedges(scene))
    assert paths.reflection_first.tolist() == [True, False]
    assert paths.n0.tolist() == [[-1., 0., 0.], [0., 1., 0.]]
    assert paths.reflection_normal.tolist() == [[1., 0., 0.]] * 2


def test_mirror_without_material_blocks_but_returns_no_field():
    scene = _scene()
    scene.tx_array = scene.rx_array = rt.PlanarArray(1, 1)
    scene.add(rt.Transmitter("tx", _TX))
    scene.add(rt.Receiver("rx", _RX))
    paths = rt.PathSolver()(scene, max_depth=2, diffraction=True, reflected_diffraction=True,
                            refraction=False, los=False, samples_per_src=512)
    mixed = (paths.interactions != 0).all(2)
    assert mixed.sum() == 1
    assert not paths.a_complex[:, 0, :, 0][mixed].any()

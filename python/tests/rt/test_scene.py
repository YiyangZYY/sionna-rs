#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Tests for Milestone 2 of ``sionna_rs.rt``: SceneObject, Mitsuba XML parser,
Scene, load_scene, scenes registry, and Rust+CUDA BVH ray tracing.
"""

from __future__ import annotations

import math
import os
import tempfile

import numpy as np
import pytest
import torch

from sionna_rs.rt import scenes
from sionna_rs.rt.antenna_array import PlanarArray
from sionna_rs.rt.constants import (
    DEFAULT_BANDWIDTH,
    DEFAULT_FREQUENCY,
    DEFAULT_TEMPERATURE,
    SPEED_OF_LIGHT,
)
from sionna_rs.rt.radio_devices import Receiver, Transmitter
from sionna_rs.rt.radio_materials import (
    AbsorberMaterial,
    ITURadioMaterial,
    RadioMaterial,
)
from sionna_rs.rt.scene import Scene, load_scene, load_scene_from_string
from sionna_rs.rt.scene_object import SceneObject
from sionna_rs.rt.scene_utils import parse_mitsuba_xml, parse_mitsuba_xml_string

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
MUNICH_XML = os.path.join(
    REPO_ROOT, "refCode", "sionna-rt", "src", "sionna", "rt", "scenes", "munich", "munich.xml"
)
ETOILE_XML = os.path.join(
    REPO_ROOT, "refCode", "sionna-rt", "src", "sionna", "rt", "scenes", "etoile", "etoile.xml"
)

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


###############################################################################
# 1. Scenes registry
###############################################################################


def test_scenes_registry():
    assert scenes.empty == "__empty__"
    for attr in (
        "box",
        "box_knife",
        "box_one_screen",
        "box_two_screens",
        "double_reflector",
        "floor_wall",
        "simple_reflector",
        "simple_street_canyon",
        "simple_street_canyon_with_cars",
        "simple_wedge",
        "triple_reflector",
        "low_poly_car",
        "sphere",
    ):
        path = getattr(scenes, attr)
        assert os.path.isfile(path), f"Missing scene asset for scenes.{attr}: {path}"


###############################################################################
# 2. SceneObject
###############################################################################


def test_scene_object_transforms_and_normals():
    verts = np.array(
        [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    mat = ITURadioMaterial(name="metal-plate", itu_type="metal", thickness=0.01)

    obj = SceneObject(
        name="mesh-plate",
        vertices=verts,
        faces=faces,
        radio_material=mat,
    )
    assert obj.name == "plate"
    assert obj.num_vertices == 4
    assert obj.num_faces == 2
    assert isinstance(obj.object_id, int)

    # Default pose leaves vertices unchanged
    assert torch.allclose(obj.world_vertices(), obj.vertices)
    bmin, bmax = obj.bounding_box()
    assert torch.allclose(bmin, torch.tensor([-1.0, -1.0, 0.0]))
    assert torch.allclose(bmax, torch.tensor([1.0, 1.0, 0.0]))

    normals = obj.face_normals()
    assert normals.shape == (2, 3)
    assert torch.allclose(normals, torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]))

    # Scaling, rotation (90 deg about x-axis: pitch=0, roll=pi/2), translation
    obj.scaling = (2.0, 3.0, 1.0)
    obj.position = (10.0, -5.0, 2.0)
    bmin, bmax = obj.bounding_box()
    assert torch.allclose(bmin, torch.tensor([8.0, -8.0, 2.0]))
    assert torch.allclose(bmax, torch.tensor([12.0, -2.0, 2.0]))

    # Rotate 90 deg around z-axis (alpha = pi/2): swaps x and y extents
    obj.orientation = (math.pi / 2.0, 0.0, 0.0)
    bmin, bmax = obj.bounding_box()
    assert torch.allclose(bmin, torch.tensor([7.0, -7.0, 2.0]), atol=1e-5)
    assert torch.allclose(bmax, torch.tensor([13.0, -3.0, 2.0]), atol=1e-5)

    # Velocity & clone
    obj.velocity = (1.0, 2.0, 3.0)
    assert torch.allclose(obj.velocity, torch.tensor([1.0, 2.0, 3.0]))
    cloned = obj.clone(name="plate-copy")
    assert cloned.name == "plate-copy"
    assert cloned.object_id != obj.object_id
    assert torch.allclose(cloned.world_vertices(), obj.world_vertices())

    with pytest.raises(ValueError):
        obj.scaling = -1.0


def test_scene_object_from_ply_file():
    mat = ITURadioMaterial(name="car-mat", itu_type="metal")
    car = SceneObject(name="car", fname=scenes.low_poly_car, radio_material=mat)
    assert car.num_vertices > 0
    assert car.num_faces > 0
    sphere = SceneObject(name="sphere", fname=scenes.sphere, radio_material=mat)
    assert sphere.num_vertices > 0
    assert sphere.num_faces > 0


###############################################################################
# 3. Pure-Python Mitsuba XML parser (BSDFs, primitives, transforms, OBJ)
###############################################################################


def test_xml_parser_bsdfs_primitives_and_transforms():
    xml = """
    <scene version="3.0.0">
        <bsdf type="diffuse" id="mat-itu_concrete">
            <rgb name="reflectance" value="0.5, 0.5, 0.5"/>
        </bsdf>
        <bsdf type="twosided" id="mat-itu_wood">
            <bsdf type="diffuse">
                <rgb name="reflectance" value="0.3, 0.2, 0.1"/>
            </bsdf>
        </bsdf>
        <bsdf type="conductor" id="metal_cond"/>
        <bsdf type="dielectric" id="glass_diel"/>
        <bsdf type="radio_material" id="custom_rm">
            <float name="relative_permittivity" value="4.2"/>
            <float name="conductivity" value="0.05"/>
            <float name="thickness" value="0.25"/>
        </bsdf>
        <bsdf type="absorber" id="abs_mat"/>
        <bsdf type="diffuse" id="plain_diff">
            <rgb name="reflectance" value="0.8, 0.1, 0.1"/>
        </bsdf>

        <shape type="rectangle" id="rect_shifted">
            <transform name="to_world">
                <scale x="2" y="3" z="1"/>
                <rotate x="0" y="0" z="1" angle="90"/>
                <translate x="10" y="0" z="5"/>
            </transform>
            <ref id="mat-itu_concrete"/>
        </shape>

        <shape type="cube" id="unit_cube">
            <transform name="to_world">
                <matrix value="1 0 0 0  0 1 0 0  0 0 1 2  0 0 0 1"/>
            </transform>
            <ref id="metal_cond"/>
        </shape>

        <shape type="rectangle" id="lookat_rect">
            <transform name="to_world">
                <lookat origin="0, 0, 10" target="0, 0, 0" up="0, 1, 0"/>
            </transform>
            <ref id="abs_mat"/>
        </shape>
    </scene>
    """
    objects, materials = parse_mitsuba_xml_string(xml)
    assert len(objects) == 3

    assert isinstance(materials["itu_concrete"], ITURadioMaterial)
    assert materials["itu_concrete"].itu_type == "concrete"
    assert isinstance(materials["itu_wood"], ITURadioMaterial)
    assert materials["itu_wood"].itu_type == "wood"
    assert isinstance(materials["metal_cond"], ITURadioMaterial)
    assert materials["metal_cond"].itu_type == "metal"
    assert isinstance(materials["glass_diel"], ITURadioMaterial)
    assert materials["glass_diel"].itu_type == "glass"
    assert isinstance(materials["custom_rm"], RadioMaterial)
    assert math.isclose(materials["custom_rm"].relative_permittivity.item(), 4.2, rel_tol=1e-5)
    assert math.isclose(materials["custom_rm"].conductivity.item(), 0.05, rel_tol=1e-5)
    assert math.isclose(materials["custom_rm"].thickness.item(), 0.25, rel_tol=1e-5)
    assert isinstance(materials["abs_mat"], AbsorberMaterial)
    assert isinstance(materials["plain_diff"], RadioMaterial)

    # Check rectangle transform: [-1,1]^2 scaled by (2,3) -> [-2,2]x[-3,3],
    # rotated 90 deg around z -> [-3,3]x[-2,2], translated by (10,0,5) -> [7,13]x[-2,2] at z=5
    rect = objects[0]
    bmin, bmax = rect.bounding_box()
    assert torch.allclose(bmin, torch.tensor([7.0, -2.0, 5.0]), atol=1e-5)
    assert torch.allclose(bmax, torch.tensor([13.0, 2.0, 5.0]), atol=1e-5)

    # Check cube transform: [-1,1]^3 shifted by z=+2 -> [-1,1]x[-1,1]x[1,3]
    cube = objects[1]
    assert cube.num_faces == 12
    cmin, cmax = cube.bounding_box()
    assert torch.allclose(cmin, torch.tensor([-1.0, -1.0, 1.0]), atol=1e-5)
    assert torch.allclose(cmax, torch.tensor([1.0, 1.0, 3.0]), atol=1e-5)

    # Check lookat rectangle sits at z=10
    la_rect = objects[2]
    lmin, lmax = la_rect.bounding_box()
    assert math.isclose(lmin[2].item(), 10.0, abs_tol=1e-5)
    assert math.isclose(lmax[2].item(), 10.0, abs_tol=1e-5)


def test_xml_parser_obj_mesh():
    with tempfile.TemporaryDirectory() as tmpdir:
        obj_path = os.path.join(tmpdir, "tri.obj")
        with open(obj_path, "w", encoding="utf-8") as f:
            f.write("v 0 0 0\nv 2 0 0\nv 0 2 0\nf 1 2 3\n")
        xml_path = os.path.join(tmpdir, "scene.xml")
        with open(xml_path, "w", encoding="utf-8") as f:
            f.write(
                '<scene version="3.0.0">'
                '<bsdf type="itu-radio-material" id="m"><string name="type" value="brick"/></bsdf>'
                '<shape type="obj" id="mesh-tri">'
                '<string name="filename" value="tri.obj"/>'
                '<ref id="m"/>'
                "</shape></scene>"
            )
        scene = load_scene(xml_path)
        assert "tri" in scene.objects
        assert scene.objects["tri"].num_faces == 1
        assert isinstance(scene.objects["tri"].radio_material, ITURadioMaterial)
        assert scene.objects["tri"].radio_material.itu_type == "brick"


###############################################################################
# 4. Scene properties, frequency updates, add/remove/edit & BVH invalidation
###############################################################################


def test_empty_scene_and_properties():
    s1 = load_scene()
    s2 = load_scene(scenes.empty)
    for sc in (s1, s2):
        assert len(sc.objects) == 0
        assert len(sc.radio_materials) == 0
        assert math.isclose(sc.frequency, DEFAULT_FREQUENCY)
        assert math.isclose(sc.wavelength, SPEED_OF_LIGHT / DEFAULT_FREQUENCY)
        assert math.isclose(sc.bandwidth, DEFAULT_BANDWIDTH)
        assert math.isclose(sc.temperature, DEFAULT_TEMPERATURE)
        assert sc.synthetic_array is True
        assert sc.tx_array is None
        assert sc.rx_array is None

        # Ray tracing on empty scene returns clean misses
        orig = torch.tensor([[0.0, 0.0, 5.0]])
        direction = torch.tensor([[0.0, 0.0, -1.0]])
        t, uv, ids, normal = sc.trace_closest(orig, direction)
        assert torch.isinf(t).all()
        assert (ids == -1).all()
        occ = sc.trace_occluded(orig, direction)
        assert not occ.any()


def test_scene_frequency_updates_materials_and_devices():
    sc = load_scene(scenes.simple_street_canyon)
    brick = sc.radio_materials["brick"]
    sigma_3p5 = brick.conductivity.item()

    sc.frequency = 28e9
    assert math.isclose(sc.frequency, 28e9)
    assert math.isclose(sc.wavelength, SPEED_OF_LIGHT / 28e9)
    # ITU brick conductivity increases with frequency
    assert brick.conductivity.item() > sigma_3p5

    tx = Transmitter(name="tx0", position=[0.0, 0.0, 10.0])
    rx = Receiver(name="rx0", position=[10.0, 0.0, 1.5])
    sc.add([tx, rx])
    assert sc.get("tx0") is tx
    assert sc.get("rx0") is rx
    assert "tx0" in sc.transmitters
    assert "rx0" in sc.receivers

    arr = PlanarArray(num_rows=1, num_cols=2, pattern="iso", polarization="V")
    sc.tx_array = arr
    sc.rx_array = arr
    assert sc.tx_array is arr
    assert sc.rx_array is arr

    sc.remove(["tx0", "rx0"])
    assert len(sc.transmitters) == 0
    assert len(sc.receivers) == 0


@pytest.mark.parametrize("device", DEVICES)
def test_scene_dynamic_edit_and_bvh_rebuild(device):
    sc = load_scene(scenes.empty, device=device)
    orig = torch.tensor([[0.0, 0.0, 5.0]], device=device)
    direction = torch.tensor([[0.0, 0.0, -1.0]], device=device)

    # Empty -> miss
    assert not sc.trace_occluded(orig, direction).item()

    # Dynamically add a horizontal reflector at z = 0
    verts = np.array(
        [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    mat = ITURadioMaterial(name="plate-mat", itu_type="metal", device=device)
    plate = SceneObject(name="plate", vertices=verts, faces=faces, radio_material=mat, device=device)

    sc.edit(add=plate)
    t, _, ids, _ = sc.trace_closest(orig, direction)
    assert math.isclose(t.item(), 5.0, abs_tol=1e-4)
    assert sc.object_id_to_name[int(ids[0, 0].item())] == "plate"
    assert sc.material_per_object[int(ids[0, 0].item())] is mat
    assert sc.trace_occluded(orig, direction).item() is True

    # Moving the object invalidates BVH and updates hit distance
    plate.position = (0.0, 0.0, 2.0)
    t2, _, _, _ = sc.trace_closest(orig, direction)
    assert math.isclose(t2.item(), 3.0, abs_tol=1e-4)

    # Removing the object invalidates BVH -> miss again
    sc.edit(remove="plate")
    assert len(sc.objects) == 0
    assert not sc.trace_occluded(orig, direction).item()


###############################################################################
# 5. Canonical scenes + Munich & Etoile (CPU and CUDA)
###############################################################################


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "scene_path, expected_objs, expected_mats, expected_faces",
    [
        (scenes.simple_reflector, 1, 1, 2),
        (scenes.box, 1, 1, 12),
        (scenes.simple_wedge, 1, 1, 4),
        (scenes.simple_street_canyon, 7, 5, 74),
        (MUNICH_XML, 2367, 5, 38936),
        (ETOILE_XML, 565, 4, 13098),
    ],
)
def test_load_and_build_bvh_canonical_and_city_scenes(
    device, scene_path, expected_objs, expected_mats, expected_faces
):
    if not os.path.isfile(scene_path):
        pytest.skip(f"Scene file not present: {scene_path}")

    sc = load_scene(scene_path, device=device)
    assert len(sc.objects) == expected_objs
    assert len(sc.radio_materials) == expected_mats
    total_faces = sum(o.num_faces for o in sc.objects.values())
    assert total_faces == expected_faces

    for mat in sc.radio_materials.values():
        assert isinstance(mat, ITURadioMaterial)

    bvh = sc.bvh
    assert bvh["tri_v0"].shape == (expected_faces, 3)
    assert bvh["tri_v0"].device == torch.device(device)
    assert len(sc.object_id_to_name) == expected_objs
    assert len(sc.material_per_object) == expected_objs

    # Cast a downward ray from high above the scene center and verify valid execution
    orig = torch.tensor([[0.0, 0.0, 200.0]], device=device)
    direction = torch.tensor([[0.0, 0.0, -1.0]], device=device)
    t, uv, ids, normal = sc.trace_closest(orig, direction)
    occ = sc.trace_occluded(orig, direction)
    assert t.device == torch.device(device)
    assert occ.device == torch.device(device)
    assert bool(torch.isfinite(t).item()) == bool(occ.item())


@pytest.mark.parametrize("device", DEVICES)
def test_analytic_ray_hits_simple_reflector_and_box(device):
    # 1. simple_reflector: square [-0.5, 0.5] x [-0.5, 0.5] at z = 0
    refl = load_scene(scenes.simple_reflector, device=device)
    origs = torch.tensor(
        [
            [0.0, 0.0, 4.0],    # straight down -> hit at t = 4.0
            [0.25, -0.25, 2.0], # straight down -> hit at t = 2.0
            [2.0, 0.0, 4.0],    # outside plate -> miss
            [0.0, 0.0, 4.0],    # pointing up -> miss
        ],
        device=device,
    )
    dirs = torch.tensor(
        [
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
        ],
        device=device,
    )
    t, _, ids, _ = refl.trace_closest(origs, dirs)
    occ = refl.trace_occluded(origs, dirs)

    assert math.isclose(t[0].item(), 4.0, abs_tol=1e-4)
    assert math.isclose(t[1].item(), 2.0, abs_tol=1e-4)
    assert torch.isinf(t[2]).item()
    assert torch.isinf(t[3]).item()
    assert occ.tolist() == [True, True, False, False]
    assert refl.object_id_to_name[int(ids[0, 0].item())] == "reflector"

    # 2. box: [-5, 5] x [-5, 5] x [0, 5]
    # From interior center (0, 0, 2.5), cardinal rays hit walls at exact distances:
    # +x: 5.0, -x: 5.0, +y: 5.0, -y: 5.0, +z: 2.5, -z: 2.5
    box = load_scene(scenes.box, device=device)
    box_orig = torch.tensor([[0.0, 0.0, 2.5]], device=device).expand(6, 3).contiguous()
    box_dirs = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        device=device,
    )
    t_box, _, _, _ = box.trace_closest(box_orig, box_dirs)
    expected = torch.tensor([5.0, 5.0, 5.0, 5.0, 2.5, 2.5], device=device)
    assert torch.allclose(t_box, expected, atol=1e-4)
    assert box.trace_occluded(box_orig, box_dirs).all()


def test_ray_hits_match_native_sionna_rt():
    native_rt = pytest.importorskip("sionna.rt")
    mi = pytest.importorskip("mitsuba")

    for scene_name, rs_path, native_path, origs_np, dirs_np in [
        (
            "simple_reflector",
            scenes.simple_reflector,
            native_rt.scene.simple_reflector,
            np.array(
                [[0.0, 0.0, 3.5], [0.3, 0.2, 1.7], [0.0, 0.0, -2.0], [1.5, 0.0, 3.0]],
                dtype=np.float32,
            ),
            np.array(
                [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
                dtype=np.float32,
            ),
        ),
        (
            "box",
            scenes.box,
            native_rt.scene.box,
            np.array(
                [
                    [0.0, 0.0, 2.5],
                    [1.0, -1.0, 2.0],
                    [0.0, 0.0, 10.0],
                    [-2.0, 3.0, 1.0],
                ],
                dtype=np.float32,
            ),
            np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, -1.0],
                    [0.0, 0.0, -1.0],
                ],
                dtype=np.float32,
            ),
        ),
    ]:
        rs_scene = load_scene(rs_path, device="cpu")
        native_scene = native_rt.load_scene(native_path, merge_shapes=False)

        assert len(rs_scene.objects) == len(native_scene.objects)
        assert set(rs_scene.objects.keys()) == set(native_scene.objects.keys())

        t_rs, _, _, _ = rs_scene.trace_closest(
            torch.from_numpy(origs_np), torch.from_numpy(dirs_np)
        )

        # Native Mitsuba ray_intersect
        mi_orig = mi.Point3f(origs_np[:, 0], origs_np[:, 1], origs_np[:, 2])
        mi_dir = mi.Vector3f(dirs_np[:, 0], dirs_np[:, 1], dirs_np[:, 2])
        si = native_scene.mi_scene.ray_intersect(mi.Ray3f(mi_orig, mi_dir))
        t_native = np.asarray(si.t, dtype=np.float32)

        for i in range(len(origs_np)):
            if np.isinf(t_native[i]):
                assert torch.isinf(t_rs[i]).item(), f"{scene_name} ray {i} expected miss"
            else:
                assert math.isclose(
                    t_rs[i].item(), float(t_native[i]), rel_tol=1e-4, abs_tol=1e-4
                ), f"{scene_name} ray {i}: rs={t_rs[i].item()} vs native={t_native[i]}"


def test_merge_shapes_option():
    sc_unmerged = load_scene(scenes.simple_street_canyon, merge_shapes=False)
    sc_merged = load_scene(scenes.simple_street_canyon, merge_shapes=True)
    # 7 shapes across 5 materials -> 5 merged shapes
    assert len(sc_unmerged.objects) == 7
    assert len(sc_merged.objects) == 5
    assert sum(o.num_faces for o in sc_merged.objects.values()) == sum(
        o.num_faces for o in sc_unmerged.objects.values()
    )

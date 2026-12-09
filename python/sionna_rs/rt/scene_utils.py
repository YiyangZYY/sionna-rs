#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Pure-Python Mitsuba XML scene parser and scene-editing utilities.

Ported from ``sionna/rt/scene_utils.py`` (Sionna RT 2.2.1).
Uses only Python's standard library ``xml.etree.ElementTree``, NumPy, and
PyTorch — zero Mitsuba or Dr.Jit dependencies.
"""

from __future__ import annotations

import math
import os
import re
from typing import Dict, List, Tuple
import xml.etree.ElementTree as ET

import numpy as np
import torch

from .constants import DEFAULT_THICKNESS
from .radio_materials import (
    AbsorberMaterial,
    ITU_MATERIALS_PROPERTIES,
    ITURadioMaterial,
    RadioMaterial,
    RadioMaterialBase,
)
from .scene_object import SceneObject
from .utils.meshes import load_mesh

# Built-in primitive meshes matching Mitsuba 3 conventions
_RECTANGLE_VERTICES = np.array(
    [
        [-1.0, -1.0, 0.0],
        [1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
    ],
    dtype=np.float32,
)
_RECTANGLE_FACES = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)

# Unit cube [-1, 1]^3 with outward-pointing normals
_CUBE_VERTICES = np.array(
    [
        [-1.0, -1.0, -1.0],  # 0
        [1.0, -1.0, -1.0],   # 1
        [1.0, 1.0, -1.0],    # 2
        [-1.0, 1.0, -1.0],   # 3
        [-1.0, -1.0, 1.0],   # 4
        [1.0, -1.0, 1.0],    # 5
        [1.0, 1.0, 1.0],     # 6
        [-1.0, 1.0, 1.0],    # 7
    ],
    dtype=np.float32,
)
_CUBE_FACES = np.array(
    [
        [4, 5, 6], [4, 6, 7],  # +z
        [0, 2, 1], [0, 3, 2],  # -z
        [1, 2, 6], [1, 6, 5],  # +x
        [0, 4, 7], [0, 7, 3],  # -x
        [2, 3, 7], [2, 7, 6],  # +y
        [0, 1, 5], [0, 5, 4],  # -y
    ],
    dtype=np.int32,
)


def _parse_floats(text: str) -> List[float]:
    """Parse space- and/or comma-separated floats."""
    return [float(tok) for tok in re.split(r"[\s,]+", text.strip()) if tok]


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in ("true", "1", "yes")


def _parse_color(bsdf_elem: ET.Element) -> Tuple[float, float, float] | None:
    """Extract an optional RGB color tuple in [0, 1] from a BSDF element."""
    for pname in ("color", "reflectance", "base_color"):
        rgb_el = bsdf_elem.find(f".//rgb[@name='{pname}']")
        if rgb_el is not None and "value" in rgb_el.attrib:
            vals = _parse_floats(rgb_el.attrib["value"])
            if len(vals) == 1:
                c = max(0.0, min(1.0, vals[0]))
                return (c, c, c)
            if len(vals) >= 3:
                return tuple(max(0.0, min(1.0, vals[i])) for i in range(3))
    return None


def _get_float_prop(elem: ET.Element, name: str, default: float) -> float:
    child = elem.find(f"float[@name='{name}']")
    if child is not None and "value" in child.attrib:
        return float(child.attrib["value"])
    return default


def _get_string_prop(
    elem: ET.Element, name: str, default: str | None = None
) -> str | None:
    child = elem.find(f"string[@name='{name}']")
    if child is not None and "value" in child.attrib:
        return child.attrib["value"]
    return default


def _get_bool_prop(elem: ET.Element, name: str, default: bool = False) -> bool:
    child = elem.find(f"boolean[@name='{name}']")
    if child is not None and "value" in child.attrib:
        return _parse_bool(child.attrib["value"])
    return default


def _substitute_defaults(root: ET.Element) -> None:
    """Expand Mitsuba ``<default name="..." value="..."/>`` ``$var`` references."""
    defaults: Dict[str, str] = {}
    for el in root.findall("default"):
        k = el.attrib.get("name")
        v = el.attrib.get("value")
        if k is not None and v is not None:
            defaults[k] = v
    if not defaults:
        return

    pattern = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        return defaults.get(key, match.group(0))

    for el in root.iter():
        for k, v in list(el.attrib.items()):
            if "$" in v:
                el.attrib[k] = pattern.sub(_replace, v)


def _parse_bsdf(
    bsdf_elem: ET.Element,
    fallback_name: str | None = None,
    default_thickness: float = DEFAULT_THICKNESS,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> RadioMaterialBase:
    """Convert a Mitsuba ``<bsdf>`` XML element into a ``RadioMaterialBase``."""
    bsdf_type = (bsdf_elem.attrib.get("type") or "").strip().lower()
    mat_id = bsdf_elem.attrib.get("id") or fallback_name
    if not mat_id:
        bsdf_str = ET.tostring(bsdf_elem, encoding="unicode")
        raise ValueError(
            "Error when loading scene: found BSDF element without 'id' "
            f"attribute:\n{bsdf_str}"
        )

    # Unwrap `twosided` wrapper while preserving outer id
    if bsdf_type == "twosided":
        inner = bsdf_elem.find("bsdf")
        if inner is not None:
            # Check if outer id specifies an ITU material even if inner is diffuse
            stripped_outer = mat_id[4:] if mat_id.startswith("mat-") else mat_id
            if stripped_outer.startswith(("itu_", "itu-")):
                itu_type = _get_string_prop(bsdf_elem, "type") or stripped_outer[4:]
                thickness = _get_float_prop(bsdf_elem, "thickness", default_thickness)
                color = _parse_color(bsdf_elem)
                return ITURadioMaterial(
                    name=mat_id,
                    itu_type=itu_type,
                    thickness=thickness,
                    color=color,
                    dtype=dtype,
                    device=device,
                )
            inner_id = inner.attrib.get("id")
            if not inner_id:
                inner.attrib["id"] = mat_id
            return _parse_bsdf(
                inner,
                fallback_name=mat_id,
                default_thickness=default_thickness,
                dtype=dtype,
                device=device,
            )

    stripped = mat_id[4:] if mat_id.startswith("mat-") else mat_id
    thickness = _get_float_prop(bsdf_elem, "thickness", default_thickness)
    scattering_coeff = _get_float_prop(bsdf_elem, "scattering_coefficient", 0.0)
    xpd_coeff = _get_float_prop(bsdf_elem, "xpd_coefficient", 0.0)
    scattering_pattern = (
        _get_string_prop(bsdf_elem, "scattering_pattern", "lambertian")
        or "lambertian"
    )
    color = _parse_color(bsdf_elem)

    # 1. Explicit ITU radio material or legacy `itu_*` / `mat-itu_*` BSDF name
    if bsdf_type == "itu-radio-material" or stripped.startswith(("itu_", "itu-")):
        itu_type = _get_string_prop(bsdf_elem, "type")
        if itu_type is None:
            itu_type = stripped[4:] if stripped.startswith(("itu_", "itu-")) else stripped
        return ITURadioMaterial(
            name=mat_id,
            itu_type=itu_type,
            thickness=thickness,
            scattering_coefficient=scattering_coeff,
            xpd_coefficient=xpd_coeff,
            scattering_pattern=scattering_pattern,
            color=color,
            dtype=dtype,
            device=device,
        )

    # 2. Absorber material
    if bsdf_type in (
        "absorber",
        "absorber-material",
        "absorber-radio-material",
        "absorber_material",
    ):
        return AbsorberMaterial(
            name=mat_id,
            color=color,
            dtype=dtype,
            device=device,
        )

    # 3. Custom radio material
    if bsdf_type in ("radio-material", "radio_material"):
        eta_r = _get_float_prop(bsdf_elem, "relative_permittivity", 1.0)
        sigma = _get_float_prop(bsdf_elem, "conductivity", 0.0)
        return RadioMaterial(
            name=mat_id,
            relative_permittivity=eta_r,
            conductivity=sigma,
            thickness=thickness,
            scattering_coefficient=scattering_coeff,
            xpd_coefficient=xpd_coeff,
            scattering_pattern=scattering_pattern,
            color=color,
            dtype=dtype,
            device=device,
        )

    # 4. Conductor -> ITU metal
    if bsdf_type in ("conductor", "roughconductor"):
        return ITURadioMaterial(
            name=mat_id,
            itu_type="metal",
            thickness=thickness,
            scattering_coefficient=scattering_coeff,
            xpd_coefficient=xpd_coeff,
            scattering_pattern=scattering_pattern,
            color=color,
            dtype=dtype,
            device=device,
        )

    # 5. Dielectric -> ITU glass (or custom RadioMaterial if relative_permittivity given)
    if bsdf_type in ("dielectric", "roughdielectric", "thindielectric"):
        if bsdf_elem.find("float[@name='relative_permittivity']") is not None:
            eta_r = _get_float_prop(bsdf_elem, "relative_permittivity", 1.0)
            sigma = _get_float_prop(bsdf_elem, "conductivity", 0.0)
            return RadioMaterial(
                name=mat_id,
                relative_permittivity=eta_r,
                conductivity=sigma,
                thickness=thickness,
                scattering_coefficient=scattering_coeff,
                xpd_coefficient=xpd_coeff,
                scattering_pattern=scattering_pattern,
                color=color,
                dtype=dtype,
                device=device,
            )
        return ITURadioMaterial(
            name=mat_id,
            itu_type="glass",
            thickness=thickness,
            scattering_coefficient=scattering_coeff,
            xpd_coefficient=xpd_coeff,
            scattering_pattern=scattering_pattern,
            color=color,
            dtype=dtype,
            device=device,
        )

    # 6. Diffuse / principled / plastic / generic visual BSDF
    if stripped in ITU_MATERIALS_PROPERTIES:
        return ITURadioMaterial(
            name=mat_id,
            itu_type=stripped,
            thickness=thickness,
            color=color,
            dtype=dtype,
            device=device,
        )

    eta_r = _get_float_prop(bsdf_elem, "relative_permittivity", 1.0)
    sigma = _get_float_prop(bsdf_elem, "conductivity", 0.0)
    return RadioMaterial(
        name=mat_id,
        relative_permittivity=eta_r,
        conductivity=sigma,
        thickness=thickness,
        scattering_coefficient=scattering_coeff,
        xpd_coefficient=xpd_coeff,
        scattering_pattern=scattering_pattern,
        color=color,
        dtype=dtype,
        device=device,
    )


def _rotation_axis_angle(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    """4x4 homogeneous Rodrigues rotation matrix around ``axis`` by ``angle_deg``."""
    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        return np.eye(4, dtype=np.float64)
    ax = axis / norm
    theta = math.radians(angle_deg)
    c = math.cos(theta)
    s = math.sin(theta)
    t = 1.0 - c
    x, y, z = ax[0], ax[1], ax[2]
    rot3 = np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = rot3
    return m


def _lookat_matrix(
    origin: np.ndarray, target: np.ndarray, up: np.ndarray
) -> np.ndarray:
    """Mitsuba 3 ``lookat`` 4x4 homogeneous transform matrix."""
    direction = target - origin
    d_norm = float(np.linalg.norm(direction))
    if d_norm == 0.0:
        raise ValueError("`lookat` origin and target must not coincide")
    direction = direction / d_norm

    up_norm = float(np.linalg.norm(up))
    if up_norm == 0.0:
        raise ValueError("`lookat` up vector must be non-zero")
    up_unit = up / up_norm

    left = np.cross(up_unit, direction)
    l_norm = float(np.linalg.norm(left))
    if l_norm == 0.0:
        raise ValueError("`lookat` direction and up vector must not be collinear")
    left = left / l_norm
    new_up = np.cross(direction, left)

    m = np.eye(4, dtype=np.float64)
    m[:3, 0] = left
    m[:3, 1] = new_up
    m[:3, 2] = direction
    m[:3, 3] = origin
    return m


def _parse_transform(transform_elem: ET.Element) -> np.ndarray:
    """Parse a Mitsuba ``<transform>`` element into a 4x4 float64 matrix.

    In Mitsuba XML, child operations are applied in document order (first child
    applied first to local coordinates), so ``M = M_k @ ... @ M_2 @ M_1``.
    """
    mat = np.eye(4, dtype=np.float64)
    for child in transform_elem:
        tag = child.tag.lower()
        step = np.eye(4, dtype=np.float64)

        if tag == "translate":
            if "value" in child.attrib:
                vals = _parse_floats(child.attrib["value"])
                tx, ty, tz = vals[0], vals[1], vals[2]
            else:
                tx = float(child.attrib.get("x", 0.0))
                ty = float(child.attrib.get("y", 0.0))
                tz = float(child.attrib.get("z", 0.0))
            step[0, 3] = tx
            step[1, 3] = ty
            step[2, 3] = tz

        elif tag == "scale":
            if "value" in child.attrib:
                vals = _parse_floats(child.attrib["value"])
                if len(vals) == 1:
                    sx = sy = sz = vals[0]
                else:
                    sx, sy, sz = vals[0], vals[1], vals[2]
            else:
                sx = float(child.attrib.get("x", 1.0))
                sy = float(child.attrib.get("y", 1.0))
                sz = float(child.attrib.get("z", 1.0))
            step[0, 0] = sx
            step[1, 1] = sy
            step[2, 2] = sz

        elif tag == "rotate":
            angle = float(child.attrib.get("angle", 0.0))
            if "value" in child.attrib:
                axis = np.array(_parse_floats(child.attrib["value"])[:3], dtype=np.float64)
            else:
                axis = np.array(
                    [
                        float(child.attrib.get("x", 0.0)),
                        float(child.attrib.get("y", 0.0)),
                        float(child.attrib.get("z", 0.0)),
                    ],
                    dtype=np.float64,
                )
            step = _rotation_axis_angle(axis, angle)

        elif tag == "matrix":
            vals = _parse_floats(child.attrib["value"])
            if len(vals) != 16:
                raise ValueError(
                    f"`<matrix>` requires 16 values, got {len(vals)}"
                )
            step = np.array(vals, dtype=np.float64).reshape(4, 4)

        elif tag == "lookat":
            origin = np.array(_parse_floats(child.attrib["origin"])[:3], dtype=np.float64)
            target = np.array(_parse_floats(child.attrib["target"])[:3], dtype=np.float64)
            up = np.array(
                _parse_floats(child.attrib.get("up", "0, 1, 0"))[:3],
                dtype=np.float64,
            )
            step = _lookat_matrix(origin, target, up)

        else:
            raise ValueError(f"Unsupported transform element `<{tag}>`")

        mat = step @ mat

    return mat


def _apply_transform(
    vertices: np.ndarray,
    faces: np.ndarray,
    matrix: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply a 4x4 homogeneous transform to vertices; flip winding if det < 0."""
    if vertices.shape[0] == 0:
        return vertices, faces
    rot_scale = matrix[:3, :3]
    trans = matrix[:3, 3]
    v64 = vertices.astype(np.float64, copy=False)
    transformed = (v64 @ rot_scale.T + trans).astype(np.float32)
    if float(np.linalg.det(rot_scale)) < 0.0 and faces.shape[0] > 0:
        faces = faces[:, [0, 2, 1]].copy()
    return np.ascontiguousarray(transformed, dtype=np.float32), faces


def _lookup_material(
    ref_id: str,
    materials_by_raw_id: Dict[str, RadioMaterialBase],
    materials_by_name: Dict[str, RadioMaterialBase],
) -> RadioMaterialBase:
    if ref_id in materials_by_raw_id:
        return materials_by_raw_id[ref_id]
    stripped = ref_id[4:] if ref_id.startswith("mat-") else ref_id
    if stripped in materials_by_name:
        return materials_by_name[stripped]
    raise KeyError(f"Referenced BSDF id '{ref_id}' not found in scene XML")


def _parse_shape(
    shape_elem: ET.Element,
    base_dir: str,
    materials_by_raw_id: Dict[str, RadioMaterialBase],
    materials_by_name: Dict[str, RadioMaterialBase],
    default_thickness: float,
    dtype: torch.dtype,
    device: torch.device | str | None,
    shape_counter: List[int],
) -> List[SceneObject]:
    """Parse a single ``<shape>`` element (or ``<shape type="merge">``) into SceneObjects."""
    shape_type = (shape_elem.attrib.get("type") or "").strip().lower()
    if shape_type == "merge":
        merged_children: List[SceneObject] = []
        for child_shape in shape_elem.findall("shape"):
            merged_children.extend(
                _parse_shape(
                    child_shape,
                    base_dir=base_dir,
                    materials_by_raw_id=materials_by_raw_id,
                    materials_by_name=materials_by_name,
                    default_thickness=default_thickness,
                    dtype=dtype,
                    device=device,
                    shape_counter=shape_counter,
                )
            )
        return merged_children

    shape_id = shape_elem.attrib.get("id")
    if not shape_id:
        shape_counter[0] += 1
        shape_id = f"shape-{shape_counter[0]}"

    flip_normals = _get_bool_prop(shape_elem, "flip_normals", False)

    if shape_type in ("ply", "obj"):
        rel_fname = _get_string_prop(shape_elem, "filename")
        if not rel_fname:
            raise ValueError(
                f"Shape '{shape_id}' of type '{shape_type}' missing `filename`"
            )
        mesh_path = (
            rel_fname
            if os.path.isabs(rel_fname)
            else os.path.join(base_dir, rel_fname)
        )
        verts, faces = load_mesh(mesh_path, flip_normals=flip_normals)
    elif shape_type == "rectangle":
        verts = _RECTANGLE_VERTICES.copy()
        faces = (
            _RECTANGLE_FACES[:, [0, 2, 1]].copy()
            if flip_normals
            else _RECTANGLE_FACES.copy()
        )
    elif shape_type == "cube":
        verts = _CUBE_VERTICES.copy()
        faces = (
            _CUBE_FACES[:, [0, 2, 1]].copy()
            if flip_normals
            else _CUBE_FACES.copy()
        )
    else:
        raise ValueError(
            f"Unsupported shape type '{shape_type}' on shape '{shape_id}'. "
            "Supported types: 'ply', 'obj', 'rectangle', 'cube', 'merge'."
        )

    # Optional `to_world` transform
    transform_elem = shape_elem.find("transform[@name='to_world']")
    if transform_elem is None:
        transform_elem = shape_elem.find("transform")
    if transform_elem is not None:
        xform = _parse_transform(transform_elem)
        verts, faces = _apply_transform(verts, faces, xform)

    # Resolve radio material via <ref> or inline <bsdf>
    material: RadioMaterialBase | None = None
    ref_elem = shape_elem.find("ref[@name='bsdf']")
    if ref_elem is None:
        ref_elem = shape_elem.find("ref")
    if ref_elem is not None and "id" in ref_elem.attrib:
        material = _lookup_material(
            ref_elem.attrib["id"], materials_by_raw_id, materials_by_name
        )
    else:
        inline_bsdf = shape_elem.find("bsdf")
        if inline_bsdf is not None:
            fallback_mat_name = f"mat-{SceneObject.shape_id_to_name(shape_id)}"
            material = _parse_bsdf(
                inline_bsdf,
                fallback_name=fallback_mat_name,
                default_thickness=default_thickness,
                dtype=dtype,
                device=device,
            )
            raw_id = inline_bsdf.attrib.get("id") or fallback_mat_name
            materials_by_raw_id[raw_id] = material
            materials_by_name[material.name] = material
        else:
            default_name = f"default-{SceneObject.shape_id_to_name(shape_id)}"
            material = RadioMaterial(
                name=default_name,
                dtype=dtype,
                device=device,
            )
            materials_by_name[material.name] = material

    obj = SceneObject(
        name=shape_id,
        vertices=verts,
        faces=faces,
        radio_material=material,
        dtype=dtype,
        device=device,
    )
    return [obj]


def _merge_objects_by_material(
    objects: List[SceneObject],
    exclude_regex: str | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> List[SceneObject]:
    """Merge SceneObjects that share the same RadioMaterialBase instance."""
    regex = re.compile(exclude_regex) if exclude_regex is not None else None
    groups: Dict[int, List[SceneObject]] = {}
    passthrough: List[SceneObject] = []

    for obj in objects:
        if (regex is not None and regex.search(obj.name)) or obj.radio_material is None:
            passthrough.append(obj)
            continue
        mat_key = id(obj.radio_material)
        groups.setdefault(mat_key, []).append(obj)

    result: List[SceneObject] = []
    for group in groups.values():
        if len(group) == 1:
            result.append(group[0])
            continue
        mat = group[0].radio_material
        all_verts = []
        all_faces = []
        v_offset = 0
        for obj in group:
            v = obj.world_vertices()
            f = obj.faces
            all_verts.append(v)
            all_faces.append(f + v_offset)
            v_offset += int(v.shape[0])
        merged_v = torch.cat(all_verts, dim=0)
        merged_f = torch.cat(all_faces, dim=0)
        merged_name = f"merged-{mat.name}" if mat is not None else "merged"
        result.append(
            SceneObject(
                name=merged_name,
                vertices=merged_v,
                faces=merged_f,
                radio_material=mat,
                dtype=dtype,
                device=device,
            )
        )

    result.extend(passthrough)
    return result


def parse_mitsuba_xml_string(
    xml_string: str,
    base_dir: str = ".",
    *,
    merge_shapes: bool = False,
    merge_shapes_exclude_regex: str | None = None,
    default_thickness: float = DEFAULT_THICKNESS,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tuple[List[SceneObject], Dict[str, RadioMaterialBase]]:
    """Parse a Mitsuba XML scene string into ``(objects, materials)``.

    Parameters
    ----------
    xml_string : str
        Contents of a Mitsuba 3 scene XML file.
    base_dir : str, default ``"."``
        Directory against which relative mesh filenames are resolved.
    merge_shapes : bool, default ``False``
        If ``True``, shapes sharing the same radio material are merged into a
        single :class:`SceneObject`.
    merge_shapes_exclude_regex : str, optional
        Optional regex of shape names excluded from merging.
    default_thickness : float, default ``DEFAULT_THICKNESS``
        Default material thickness [m] when not specified in the XML.
    dtype : torch.dtype, default ``torch.float32``
        Floating-point dtype for materials and geometry.
    device : torch.device or str, optional
        Target device for materials and geometry.

    Returns
    -------
    Tuple[List[SceneObject], Dict[str, RadioMaterialBase]]
        Parsed scene objects and dictionary of radio materials keyed by name.
    """
    root = ET.fromstring(xml_string)
    _substitute_defaults(root)

    materials_by_raw_id: Dict[str, RadioMaterialBase] = {}
    materials_by_name: Dict[str, RadioMaterialBase] = {}

    # 1. Parse top-level <bsdf> definitions
    for bsdf_elem in root.findall("./bsdf"):
        mat = _parse_bsdf(
            bsdf_elem,
            default_thickness=default_thickness,
            dtype=dtype,
            device=device,
        )
        raw_id = bsdf_elem.attrib.get("id") or mat.name
        materials_by_raw_id[raw_id] = mat
        materials_by_name[mat.name] = mat

    # 2. Parse top-level <shape> definitions
    objects: List[SceneObject] = []
    shape_counter = [0]
    for shape_elem in root.findall("./shape"):
        parsed = _parse_shape(
            shape_elem,
            base_dir=base_dir,
            materials_by_raw_id=materials_by_raw_id,
            materials_by_name=materials_by_name,
            default_thickness=default_thickness,
            dtype=dtype,
            device=device,
            shape_counter=shape_counter,
        )
        objects.extend(parsed)

    if merge_shapes:
        objects = _merge_objects_by_material(
            objects,
            exclude_regex=merge_shapes_exclude_regex,
            dtype=dtype,
            device=device,
        )

    return objects, materials_by_name


def parse_mitsuba_xml(
    xml_path: str,
    *,
    merge_shapes: bool = False,
    merge_shapes_exclude_regex: str | None = None,
    default_thickness: float = DEFAULT_THICKNESS,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tuple[List[SceneObject], Dict[str, RadioMaterialBase]]:
    """Parse a Mitsuba XML scene file into ``(objects, materials)``.

    Parameters
    ----------
    xml_path : str
        Path to a Mitsuba XML scene file.
    merge_shapes : bool, default ``False``
        If ``True``, shapes sharing the same radio material are merged.
    merge_shapes_exclude_regex : str, optional
        Optional regex of shape names excluded from merging.
    default_thickness : float, default ``DEFAULT_THICKNESS``
        Default material thickness [m] when not specified in the XML.
    dtype : torch.dtype, default ``torch.float32``
        Floating-point dtype for materials and geometry.
    device : torch.device or str, optional
        Target device for materials and geometry.

    Returns
    -------
    Tuple[List[SceneObject], Dict[str, RadioMaterialBase]]
        Parsed scene objects and dictionary of radio materials keyed by name.
    """
    abs_path = os.path.abspath(xml_path)
    base_dir = os.path.dirname(abs_path)
    with open(abs_path, "r", encoding="utf-8") as f:
        xml_string = f.read()

    return parse_mitsuba_xml_string(
        xml_string,
        base_dir=base_dir,
        merge_shapes=merge_shapes,
        merge_shapes_exclude_regex=merge_shapes_exclude_regex,
        default_thickness=default_thickness,
        dtype=dtype,
        device=device,
    )

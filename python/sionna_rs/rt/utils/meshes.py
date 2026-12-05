#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Pure-Python/NumPy triangle mesh reader (.ply and .obj) and mesh transforms.

Ported from ``sionna/rt/utils/meshes.py`` (Sionna RT 2.2.1) without Mitsuba.
"""

from __future__ import annotations

import os
import struct
from typing import Tuple

import numpy as np
import torch

from .geometry import rotation_matrix

_PLY_TYPE_MAP = {
    "char": ("b", 1, np.int8),
    "int8": ("b", 1, np.int8),
    "uchar": ("B", 1, np.uint8),
    "uint8": ("B", 1, np.uint8),
    "short": ("h", 2, np.int16),
    "int16": ("h", 2, np.int16),
    "ushort": ("H", 2, np.uint16),
    "uint16": ("H", 2, np.uint16),
    "int": ("i", 4, np.int32),
    "int32": ("i", 4, np.int32),
    "uint": ("I", 4, np.uint32),
    "uint32": ("I", 4, np.uint32),
    "float": ("f", 4, np.float32),
    "float32": ("f", 4, np.float32),
    "double": ("d", 8, np.float64),
    "float64": ("d", 8, np.float64),
}


def _read_ply(fname: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read an ASCII or binary (little/big endian) PLY triangle mesh."""
    with open(fname, "rb") as f:
        first_line = f.readline().decode("ascii", errors="strict").strip()
        if first_line != "ply":
            raise ValueError(f"Not a valid PLY file: {fname}")

        fmt = None
        elements = []  # list of (name, count, properties)
        current_elem = None

        while True:
            raw_line = f.readline()
            if not raw_line:
                raise ValueError(f"Unexpected EOF in PLY header: {fname}")
            line = raw_line.decode("ascii", errors="strict").strip()
            if not line or line.startswith("comment") or line.startswith("obj_info"):
                continue
            if line == "end_header":
                break
            parts = line.split()
            if parts[0] == "format":
                fmt = parts[1]
            elif parts[0] == "element":
                current_elem = (parts[1], int(parts[2]), [])
                elements.append(current_elem)
            elif parts[0] == "property":
                if current_elem is None:
                    raise ValueError(f"PLY property before element in {fname}")
                if parts[1] == "list":
                    current_elem[2].append(("list", parts[2], parts[3], parts[4]))
                else:
                    current_elem[2].append(("scalar", parts[1], parts[2]))

        if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
            raise ValueError(f"Unsupported PLY format '{fmt}' in {fname}")

        vertices = np.zeros((0, 3), dtype=np.float32)
        faces_list = []

        if fmt == "ascii":
            for elem_name, count, props in elements:
                if elem_name == "vertex":
                    prop_names = [p[2] for p in props if p[0] == "scalar"]
                    ix = prop_names.index("x")
                    iy = prop_names.index("y")
                    iz = prop_names.index("z")
                    verts = np.empty((count, 3), dtype=np.float32)
                    for i in range(count):
                        toks = f.readline().decode("ascii").split()
                        verts[i, 0] = float(toks[ix])
                        verts[i, 1] = float(toks[iy])
                        verts[i, 2] = float(toks[iz])
                    vertices = verts
                elif elem_name == "face":
                    for _ in range(count):
                        toks = f.readline().decode("ascii").split()
                        n_idx = int(toks[0])
                        idxs = [int(toks[1 + k]) for k in range(n_idx)]
                        for k in range(1, n_idx - 1):
                            faces_list.append((idxs[0], idxs[k], idxs[k + 1]))
                else:
                    for _ in range(count):
                        f.readline()
        else:
            endian = "<" if fmt == "binary_little_endian" else ">"
            for elem_name, count, props in elements:
                has_list = any(p[0] == "list" for p in props)
                if elem_name == "vertex" and not has_list:
                    dtype_fields = []
                    for idx_p, (_, ptype, pname) in enumerate(props):
                        _, _, np_dt = _PLY_TYPE_MAP[ptype]
                        dtype_fields.append((pname, np.dtype(np_dt).newbyteorder(endian)))
                    rec_dtype = np.dtype(dtype_fields)
                    raw = f.read(count * rec_dtype.itemsize)
                    arr = np.frombuffer(raw, dtype=rec_dtype, count=count)
                    vertices = np.column_stack(
                        [arr["x"], arr["y"], arr["z"]]
                    ).astype(np.float32, copy=False)
                elif elem_name == "face":
                    # Fast path: single list property of fixed-size faces or general fallback
                    if len(props) == 1 and props[0][0] == "list":
                        _, count_type, idx_type, _ = props[0]
                        c_fmt, c_sz, _ = _PLY_TYPE_MAP[count_type]
                        i_fmt, i_sz, _ = _PLY_TYPE_MAP[idx_type]
                        c_struct = struct.Struct(endian + c_fmt)
                        for _ in range(count):
                            (n_idx,) = c_struct.unpack(f.read(c_sz))
                            idxs = struct.unpack(
                                f"{endian}{n_idx}{i_fmt}",
                                f.read(n_idx * i_sz),
                            )
                            for k in range(1, n_idx - 1):
                                faces_list.append((idxs[0], idxs[k], idxs[k + 1]))
                    else:
                        for _ in range(count):
                            for prop in props:
                                if prop[0] == "list":
                                    _, count_type, idx_type, pname = prop
                                    c_fmt, c_sz, _ = _PLY_TYPE_MAP[count_type]
                                    i_fmt, i_sz, _ = _PLY_TYPE_MAP[idx_type]
                                    (n_idx,) = struct.unpack(endian + c_fmt, f.read(c_sz))
                                    idxs = struct.unpack(
                                        f"{endian}{n_idx}{i_fmt}",
                                        f.read(n_idx * i_sz),
                                    )
                                    if pname in ("vertex_indices", "vertex_index"):
                                        for k in range(1, n_idx - 1):
                                            faces_list.append((idxs[0], idxs[k], idxs[k + 1]))
                                else:
                                    _, ptype, _ = prop
                                    _, p_sz, _ = _PLY_TYPE_MAP[ptype]
                                    f.read(p_sz)
                else:
                    # Skip unknown element
                    if not has_list:
                        row_bytes = sum(_PLY_TYPE_MAP[p[1]][1] for p in props)
                        f.read(count * row_bytes)
                    else:
                        for _ in range(count):
                            for prop in props:
                                if prop[0] == "list":
                                    _, count_type, idx_type, _ = prop
                                    c_fmt, c_sz, _ = _PLY_TYPE_MAP[count_type]
                                    _, i_sz, _ = _PLY_TYPE_MAP[idx_type]
                                    (n_idx,) = struct.unpack(endian + c_fmt, f.read(c_sz))
                                    f.read(n_idx * i_sz)
                                else:
                                    _, ptype, _ = prop
                                    f.read(_PLY_TYPE_MAP[ptype][1])

        faces = (
            np.asarray(faces_list, dtype=np.int32)
            if faces_list
            else np.zeros((0, 3), dtype=np.int32)
        )
        return np.ascontiguousarray(vertices, dtype=np.float32), np.ascontiguousarray(
            faces, dtype=np.int32
        )


def _read_obj(fname: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read a Wavefront OBJ triangle mesh (fan-triangulating polygons)."""
    verts = []
    faces = []
    with open(fname, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "v" and len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif tag == "f" and len(parts) >= 4:
                n_verts = len(verts)
                idxs = []
                for tok in parts[1:]:
                    v_str = tok.split("/")[0]
                    idx = int(v_str)
                    idxs.append(idx - 1 if idx > 0 else n_verts + idx)
                for k in range(1, len(idxs) - 1):
                    faces.append((idxs[0], idxs[k], idxs[k + 1]))

    vertices = (
        np.asarray(verts, dtype=np.float32)
        if verts
        else np.zeros((0, 3), dtype=np.float32)
    )
    faces_arr = (
        np.asarray(faces, dtype=np.int32)
        if faces
        else np.zeros((0, 3), dtype=np.int32)
    )
    return vertices, faces_arr


def load_mesh(
    fname: str,
    flip_normals: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a ``.ply`` or ``.obj`` triangle mesh.

    Returns ``(vertices, faces)`` with ``vertices`` of shape ``[V, 3]`` (``float32``)
    and ``faces`` of shape ``[F, 3]`` (``int32``).
    If ``flip_normals`` is True, face winding is reversed (swapping columns 1 and 2).
    """
    ext = os.path.splitext(fname)[1].lower().lstrip(".")
    if ext == "ply":
        vertices, faces = _read_ply(fname)
    elif ext == "obj":
        vertices, faces = _read_obj(fname)
    else:
        raise ValueError("Invalid mesh type. Supported types: `ply` and `obj`")

    if flip_normals and faces.shape[0] > 0:
        faces = faces[:, [0, 2, 1]].copy()
    return vertices, faces


def transform_mesh(
    vertices: torch.Tensor | np.ndarray,
    translation: torch.Tensor | np.ndarray | Tuple[float, float, float] | None = None,
    rotation: torch.Tensor | np.ndarray | Tuple[float, float, float] | None = None,
    scale: torch.Tensor | np.ndarray | Tuple[float, float, float] | None = None,
) -> torch.Tensor | np.ndarray:
    r"""Transform mesh vertices by centering, scaling, rotating, and translating.

    Matches Sionna RT 2.2.1's ``transform_mesh`` order:
    1. Center around bounding-box midpoint ``c = 0.5 * (min + max)``
    2. Scale
    3. Rotate by Euler angles ``(alpha, beta, gamma)``
    4. Translate back by ``c + translation`` (or ``c`` if ``translation`` is None)
    """
    is_numpy = isinstance(vertices, np.ndarray)
    v = (
        torch.from_numpy(vertices.astype(np.float32, copy=False))
        if is_numpy
        else vertices.clone()
    )
    if v.shape[0] == 0:
        return v.numpy() if is_numpy else v

    c = 0.5 * (v.min(dim=0).values + v.max(dim=0).values)
    v = v - c

    if scale is not None:
        s = torch.as_tensor(scale, dtype=v.dtype, device=v.device)
        v = v * s

    if rotation is not None:
        rot = torch.as_tensor(rotation, dtype=v.dtype, device=v.device)
        rot_mat = rotation_matrix(rot)
        v = torch.matmul(v, rot_mat.transpose(-1, -2))

    if translation is None:
        v = v + c
    else:
        t = torch.as_tensor(translation, dtype=v.dtype, device=v.device)
        v = v + (c + t)

    return v.cpu().numpy() if is_numpy else v

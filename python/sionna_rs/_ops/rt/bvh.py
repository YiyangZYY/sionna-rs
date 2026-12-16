"""BVH ray tracing as PyTorch custom operations:
`sionna_rs::bvh_trace_closest` and `sionna_rs::bvh_trace_occluded`.

Registered with `torch.library.custom_op`, so both work with `torch.compile`
and CUDA graphs. PyTorch allocates every output; the engine (`_native.rt.bvh`)
writes into it on PyTorch's current stream.
"""

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import aligned, padded, raw


def _native_mod():
    return _native.rt.bvh


def build_bvh(vertices: Tensor, faces: Tensor, obj_ids: Tensor) -> dict[str, Tensor]:
    """Build a flattened GPU-friendly SAH-binned BVH from triangle mesh tensors.

    Parameters
    ----------
    vertices : Tensor, ``[num_verts, 3]``
        Triangle vertex positions.
    faces : Tensor, ``[num_faces, 3]``
        Integer vertex indices per triangle.
    obj_ids : Tensor, ``[num_faces]``
        Integer object ID per triangle.

    Returns
    -------
    dict[str, Tensor]
        Flat BVH buffers placed on ``vertices.device``:
        ``node_bounds`` ``[N, 6]`` (float32), ``node_meta`` ``[N, 3]`` (int32),
        ``tri_v0`` ``[F, 3]`` (float32), ``tri_e1`` ``[F, 3]`` (float32),
        ``tri_e2`` ``[F, 3]`` (float32), ``tri_ids`` ``[F, 2]`` (int32).
    """
    if vertices.ndim != 2 or vertices.shape[-1] != 3:
        raise ValueError(
            f"vertices must have shape [num_verts, 3], got {list(vertices.shape)}"
        )
    if faces.ndim != 2 or faces.shape[-1] != 3:
        raise ValueError(
            f"faces must have shape [num_faces, 3], got {list(faces.shape)}"
        )
    if obj_ids.ndim != 1 or obj_ids.shape[0] != faces.shape[0]:
        raise ValueError(
            f"obj_ids must have shape [{faces.shape[0]}], got {list(obj_ids.shape)}"
        )

    device = vertices.device
    v_cpu = vertices.detach().to(device="cpu", dtype=torch.float32).contiguous()
    f_cpu = faces.detach().to(device="cpu", dtype=torch.int32).contiguous()
    o_cpu = obj_ids.detach().to(device="cpu", dtype=torch.int32).contiguous()

    node_bounds, node_meta, tri_v0, tri_e1, tri_e2, tri_ids = _native_mod().build_bvh(
        v_cpu.data_ptr(),
        v_cpu.shape[0],
        f_cpu.data_ptr(),
        f_cpu.shape[0],
        o_cpu.data_ptr(),
    )

    num_nodes = len(node_meta) // 3
    num_tris = len(tri_ids) // 2
    nb_cpu = torch.tensor(node_bounds, dtype=torch.float32).reshape(num_nodes, 6).contiguous()
    nm_cpu = torch.tensor(node_meta, dtype=torch.int32).reshape(num_nodes, 3).contiguous()
    v0_cpu = torch.tensor(tri_v0, dtype=torch.float32).reshape(num_tris, 3).contiguous()
    e1_cpu = torch.tensor(tri_e1, dtype=torch.float32).reshape(num_tris, 3).contiguous()
    e2_cpu = torch.tensor(tri_e2, dtype=torch.float32).reshape(num_tris, 3).contiguous()
    ids_cpu = torch.tensor(tri_ids, dtype=torch.int32).reshape(num_tris, 2).contiguous()

    cpu_mirror = {
        "node_bounds": nb_cpu,
        "node_meta": nm_cpu,
        "tri_v0": v0_cpu,
        "tri_e1": e1_cpu,
        "tri_e2": e2_cpu,
        "tri_ids": ids_cpu,
    }
    if device.type == "cpu":
        return {**cpu_mirror, "_cpu": cpu_mirror}
    return {
        "node_bounds": nb_cpu.to(device=device),
        "node_meta": nm_cpu.to(device=device),
        "tri_v0": v0_cpu.to(device=device),
        "tri_e1": e1_cpu.to(device=device),
        "tri_e2": e2_cpu.to(device=device),
        "tri_ids": ids_cpu.to(device=device),
        "_cpu": cpu_mirror,
    }


@torch.library.custom_op("sionna_rs::bvh_trace_closest", mutates_args=())
def _bvh_trace_closest(
    orig: Tensor,
    direction: Tensor,
    node_bounds: Tensor,
    node_meta: Tensor,
    tri_v0: Tensor,
    tri_e1: Tensor,
    tri_e2: Tensor,
    tri_ids: Tensor,
    t_min: float,
    t_max: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    num_rays = orig.shape[0]
    num_nodes = node_bounds.shape[0]
    num_tris = tri_v0.shape[0]
    device = orig.device

    if num_rays == 0:
        return (
            torch.empty(0, dtype=torch.float32, device=device),
            torch.empty(0, 2, dtype=torch.float32, device=device),
            torch.empty(0, 2, dtype=torch.int32, device=device),
            torch.empty(0, 3, dtype=torch.float32, device=device),
        )
    if num_nodes == 0 or num_tris == 0:
        return (
            torch.full((num_rays,), float("inf"), dtype=torch.float32, device=device),
            torch.zeros(num_rays, 2, dtype=torch.float32, device=device),
            torch.full((num_rays, 2), -1, dtype=torch.int32, device=device),
            torch.zeros(num_rays, 3, dtype=torch.float32, device=device),
        )

    orig_p = padded(aligned(orig), fill=0.0)
    dir_p = padded(aligned(direction), fill=1.0)
    nb = aligned(node_bounds)
    nm = aligned(node_meta)
    v0 = aligned(tri_v0)
    e1 = aligned(tri_e1)
    e2 = aligned(tri_e2)
    ids = aligned(tri_ids)

    m = orig_p.shape[0]
    out_t = torch.empty(m, dtype=torch.float32, device=device)
    out_uv = torch.empty(m, 2, dtype=torch.float32, device=device)
    out_ids = torch.empty(m, 2, dtype=torch.int32, device=device)
    out_normal = torch.empty(m, 3, dtype=torch.float32, device=device)

    _native_mod().trace_closest(
        out_t.data_ptr(),
        out_uv.data_ptr(),
        out_ids.data_ptr(),
        out_normal.data_ptr(),
        orig_p.data_ptr(),
        dir_p.data_ptr(),
        nb.data_ptr(),
        nm.data_ptr(),
        v0.data_ptr(),
        e1.data_ptr(),
        e2.data_ptr(),
        ids.data_ptr(),
        m,
        num_nodes,
        num_tris,
        float(t_min),
        float(t_max),
        *raw(orig_p),
    )
    return (
        out_t[:num_rays],
        out_uv[:num_rays],
        out_ids[:num_rays],
        out_normal[:num_rays],
    )


@_bvh_trace_closest.register_fake
def _(
    orig,
    direction,
    node_bounds,
    node_meta,
    tri_v0,
    tri_e1,
    tri_e2,
    tri_ids,
    t_min,
    t_max,
):
    num_rays = orig.shape[0]
    return (
        orig.new_empty(num_rays, dtype=torch.float32),
        orig.new_empty(num_rays, 2, dtype=torch.float32),
        orig.new_empty(num_rays, 2, dtype=torch.int32),
        orig.new_empty(num_rays, 3, dtype=torch.float32),
    )


@torch.library.custom_op("sionna_rs::bvh_trace_occluded", mutates_args=())
def _bvh_trace_occluded(
    orig: Tensor,
    direction: Tensor,
    node_bounds: Tensor,
    node_meta: Tensor,
    tri_v0: Tensor,
    tri_e1: Tensor,
    tri_e2: Tensor,
    t_min: float,
    t_max: float,
) -> Tensor:
    num_rays = orig.shape[0]
    num_nodes = node_bounds.shape[0]
    num_tris = tri_v0.shape[0]
    device = orig.device

    if num_rays == 0:
        return torch.empty(0, dtype=torch.bool, device=device)
    if num_nodes == 0 or num_tris == 0:
        return torch.zeros(num_rays, dtype=torch.bool, device=device)

    orig_p = padded(aligned(orig), fill=0.0)
    dir_p = padded(aligned(direction), fill=1.0)
    nb = aligned(node_bounds)
    nm = aligned(node_meta)
    v0 = aligned(tri_v0)
    e1 = aligned(tri_e1)
    e2 = aligned(tri_e2)

    m = orig_p.shape[0]
    out_occ = torch.empty(m, dtype=torch.bool, device=device)

    _native_mod().trace_occluded(
        out_occ.data_ptr(),
        orig_p.data_ptr(),
        dir_p.data_ptr(),
        nb.data_ptr(),
        nm.data_ptr(),
        v0.data_ptr(),
        e1.data_ptr(),
        e2.data_ptr(),
        m,
        num_nodes,
        num_tris,
        float(t_min),
        float(t_max),
        *raw(orig_p),
    )
    return out_occ[:num_rays]


@_bvh_trace_occluded.register_fake
def _(
    orig,
    direction,
    node_bounds,
    node_meta,
    tri_v0,
    tri_e1,
    tri_e2,
    t_min,
    t_max,
):
    return orig.new_empty(orig.shape[0], dtype=torch.bool)


def trace_closest(
    bvh: dict[str, Tensor],
    orig: Tensor,
    dir: Tensor,
    t_min: float = 1e-4,
    t_max: float = 1e9,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Trace closest-hit rays against ``bvh``.

    Parameters
    ----------
    bvh : dict[str, Tensor]
        BVH dictionary returned by :func:`build_bvh`.
    orig : Tensor, ``[..., 3]``
        Ray origins.
    dir : Tensor, ``[..., 3]``
        Ray directions (broadcastable with ``orig``).
    t_min, t_max : float
        Valid hit distance interval ``(t_min, t_max)``.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor, Tensor]
        ``(t, uv, ids, normal)`` with shapes ``[...]``, ``[..., 2]``,
        ``[..., 2]`` (int32 ``[obj_id, prim_id]``), and ``[..., 3]``.
        Misses have ``t = inf``, ``ids = [-1, -1]``, ``uv = 0``, ``normal = 0``.
    """
    if orig.ndim < 1 or orig.shape[-1] != 3:
        raise ValueError(f"orig must have shape [..., 3], got {list(orig.shape)}")
    if dir.ndim < 1 or dir.shape[-1] != 3:
        raise ValueError(f"dir must have shape [..., 3], got {list(dir.shape)}")

    orig_b, dir_b = torch.broadcast_tensors(orig, dir)
    batch_shape = orig_b.shape[:-1]
    num_rays = orig_b.numel() // 3
    orig_f = orig_b.reshape(num_rays, 3).to(dtype=torch.float32)
    dir_f = dir_b.reshape(num_rays, 3).to(dtype=torch.float32)

    t, uv, ids, normal = _bvh_trace_closest(
        orig_f,
        dir_f,
        bvh["node_bounds"],
        bvh["node_meta"],
        bvh["tri_v0"],
        bvh["tri_e1"],
        bvh["tri_e2"],
        bvh["tri_ids"],
        t_min,
        t_max,
    )
    return (
        t.reshape(*batch_shape),
        uv.reshape(*batch_shape, 2),
        ids.reshape(*batch_shape, 2),
        normal.reshape(*batch_shape, 3),
    )


def trace_occluded(
    bvh: dict[str, Tensor],
    orig: Tensor,
    dir: Tensor,
    t_min: float = 1e-4,
    t_max: float = 1e9,
) -> Tensor:
    """Trace occlusion (any-hit) rays against ``bvh``.

    Parameters
    ----------
    bvh : dict[str, Tensor]
        BVH dictionary returned by :func:`build_bvh`.
    orig : Tensor, ``[..., 3]``
        Ray origins.
    dir : Tensor, ``[..., 3]``
        Ray directions (broadcastable with ``orig``).
    t_min, t_max : float
        Valid hit distance interval ``(t_min, t_max)``.

    Returns
    -------
    Tensor, ``[...]`` (bool)
        ``True`` where any triangle intersects the ray in ``(t_min, t_max)``.
    """
    if orig.ndim < 1 or orig.shape[-1] != 3:
        raise ValueError(f"orig must have shape [..., 3], got {list(orig.shape)}")
    if dir.ndim < 1 or dir.shape[-1] != 3:
        raise ValueError(f"dir must have shape [..., 3], got {list(dir.shape)}")

    orig_b, dir_b = torch.broadcast_tensors(orig, dir)
    batch_shape = orig_b.shape[:-1]
    num_rays = orig_b.numel() // 3
    orig_f = orig_b.reshape(num_rays, 3).to(dtype=torch.float32)
    dir_f = dir_b.reshape(num_rays, 3).to(dtype=torch.float32)

    occ = _bvh_trace_occluded(
        orig_f,
        dir_f,
        bvh["node_bounds"],
        bvh["node_meta"],
        bvh["tri_v0"],
        bvh["tri_e1"],
        bvh["tri_e2"],
        t_min,
        t_max,
    )
    return occ.reshape(*batch_shape)


@torch.library.custom_op("sionna_rs::bvh_trace_radio_map_planar", mutates_args=())
def _bvh_trace_radio_map_planar(
    power: Tensor,
    obj_refl: Tensor,
    node_bounds: Tensor,
    node_meta: Tensor,
    tri_v0: Tensor,
    tri_e1: Tensor,
    tri_e2: Tensor,
    tri_ids: Tensor,
    plane_params: Tensor,
    num_rays: int,
    nx: int,
    ny: int,
    max_depth: int,
    max_obj_id: int,
    iso_power: int,
    coeff: float,
) -> tuple[Tensor, Tensor]:
    num_nodes = node_bounds.shape[0]
    num_tris = tri_v0.shape[0]
    device = plane_params.device
    sink = nx * ny
    if num_rays == 0 or max_depth <= 0 or num_nodes == 0 or num_tris == 0:
        return (
            torch.full((num_rays, max(max_depth, 0)), sink, dtype=torch.int32, device=device),
            torch.zeros((num_rays, max(max_depth, 0)), dtype=torch.float32, device=device),
        )

    m = ((num_rays + 63) // 64) * 64
    pow_p = padded(aligned(power), fill=0.0) if iso_power == 0 else aligned(power)
    refl_a = aligned(obj_refl)
    nb = aligned(node_bounds)
    nm = aligned(node_meta)
    v0 = aligned(tri_v0)
    e1 = aligned(tri_e1)
    e2 = aligned(tri_e2)
    ids = aligned(tri_ids)
    pp = aligned(plane_params)

    out_cells = torch.empty((m, max_depth), dtype=torch.int32, device=device)
    out_contribs = torch.empty((m, max_depth), dtype=torch.float32, device=device)

    _native_mod().trace_radio_map_planar(
        out_cells.data_ptr(),
        out_contribs.data_ptr(),
        pow_p.data_ptr(),
        refl_a.data_ptr(),
        nb.data_ptr(),
        nm.data_ptr(),
        v0.data_ptr(),
        e1.data_ptr(),
        e2.data_ptr(),
        ids.data_ptr(),
        pp.data_ptr(),
        m,
        int(num_rays),
        num_nodes,
        num_tris,
        int(nx),
        int(ny),
        int(max_depth),
        int(max_obj_id),
        int(iso_power),
        float(coeff),
        *raw(pp),
    )
    return out_cells[:num_rays], out_contribs[:num_rays]


@_bvh_trace_radio_map_planar.register_fake
def _(
    power,
    obj_refl,
    node_bounds,
    node_meta,
    tri_v0,
    tri_e1,
    tri_e2,
    tri_ids,
    plane_params,
    num_rays,
    nx,
    ny,
    max_depth,
    max_obj_id,
    iso_power,
    coeff,
):
    return (
        plane_params.new_empty((num_rays, max_depth), dtype=torch.int32),
        plane_params.new_empty((num_rays, max_depth), dtype=torch.float32),
    )


def trace_radio_map_planar(
    bvh: dict[str, Tensor],
    power: Tensor | None,
    obj_refl: Tensor,
    plane_params: Tensor,
    *,
    num_rays: int,
    nx: int,
    ny: int,
    max_depth: int,
    coeff: float,
) -> tuple[Tensor, Tensor]:
    """Fused multi-bounce specular planar radio-map kernel with on-chip Fibonacci rays."""
    dev = plane_params.device
    if power is None:
        pow_f = torch.ones(1, dtype=torch.float32, device=dev)
        iso_power = 1
    else:
        pow_f = power.reshape(-1).to(dtype=torch.float32).contiguous()
        iso_power = 0
    refl_f = obj_refl.reshape(-1).to(dtype=torch.float32).contiguous()
    pp_f = plane_params.reshape(20).to(dtype=torch.float32).contiguous()
    max_obj_id = max(int(refl_f.shape[0]) - 1, 0)
    return _bvh_trace_radio_map_planar(
        pow_f,
        refl_f,
        bvh["node_bounds"],
        bvh["node_meta"],
        bvh["tri_v0"],
        bvh["tri_e1"],
        bvh["tri_e2"],
        bvh["tri_ids"],
        pp_f,
        int(num_rays),
        nx,
        ny,
        max_depth,
        max_obj_id,
        iso_power,
        coeff,
    )


def trace_sb_chains(
    bvh: dict[str, Tensor],
    tx_pos: Tensor,
    *,
    num_rays: int,
    max_depth: int,
) -> Tensor:
    """Trace `num_rays` specular bounce chains from `tx_pos [3]` on GPU/CPU.

    Returns `out_tris [num_rays, max_depth]` int32 (`-1` on miss).
    """
    dev = bvh["node_bounds"].device
    num_nodes = bvh["node_bounds"].shape[0]
    num_tris = bvh["tri_v0"].shape[0]
    if num_rays == 0 or max_depth <= 0 or num_nodes == 0 or num_tris == 0:
        return torch.full((num_rays, max(max_depth, 0)), -1, dtype=torch.int32, device=dev)

    m = ((num_rays + 63) // 64) * 64
    out_tris = torch.empty((m, max_depth), dtype=torch.int32, device=dev)
    nb = aligned(bvh["node_bounds"])
    nm = aligned(bvh["node_meta"])
    v0 = aligned(bvh["tri_v0"])
    e1 = aligned(bvh["tri_e1"])
    e2 = aligned(bvh["tri_e2"])
    tx_l = tx_pos.detach().cpu().tolist()
    _native_mod().trace_sb_chains(
        out_tris.data_ptr(),
        nb.data_ptr(),
        nm.data_ptr(),
        v0.data_ptr(),
        e1.data_ptr(),
        e2.data_ptr(),
        m,
        int(num_rays),
        num_nodes,
        num_tris,
        float(tx_l[0]),
        float(tx_l[1]),
        float(tx_l[2]),
        int(max_depth),
        *raw(nb),
    )
    return out_tris[:num_rays]

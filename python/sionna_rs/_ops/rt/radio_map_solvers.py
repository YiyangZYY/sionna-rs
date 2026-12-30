"""Batched multi-TX planar radio-map tracing and per-ray cell projection.

Registered with `torch.library.custom_op`, so it works with `torch.compile`
and CUDA graphs. PyTorch allocates every output; the engine
(`_native.rt.radio_map_solvers`) writes into it on PyTorch's current stream.
"""

from __future__ import annotations

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import aligned, block_rows, raw


def _native_mod():
    return _native.rt.radio_map_solvers


@torch.library.custom_op("sionna_rs::rt_trace_radio_map_planar", mutates_args=())
def _rt_trace_radio_map_planar(
    tx_positions: Tensor,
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
    num_tx = tx_positions.shape[0]
    num_nodes = node_bounds.shape[0]
    num_tris = tri_v0.shape[0]
    device = plane_params.device
    sink = nx * ny
    if num_tx == 0 or num_rays == 0 or max_depth <= 0 or num_nodes == 0 or num_tris == 0:
        return (
            torch.full((num_tx, num_rays, max(max_depth, 0)), sink, dtype=torch.int32, device=device),
            torch.zeros((num_tx, num_rays, max(max_depth, 0)), dtype=torch.float32, device=device),
        )

    m = ((num_rays + 63) // 64) * 64
    tx_a = aligned(tx_positions)
    if iso_power == 0:
        if m == num_rays:
            pow_p = aligned(power)
        else:
            pow_p = torch.zeros((num_tx, m), dtype=torch.float32, device=device)
            pow_p[:, :num_rays] = power
    else:
        pow_p = aligned(power)
    refl_a = aligned(obj_refl)
    nb = aligned(node_bounds)
    nm = aligned(node_meta)
    v0 = aligned(tri_v0)
    e1 = aligned(tri_e1)
    e2 = aligned(tri_e2)
    ids = aligned(tri_ids)
    pp = aligned(plane_params)

    out_cells = torch.empty((num_tx, m, max_depth), dtype=torch.int32, device=device)
    out_contribs = torch.empty((num_tx, m, max_depth), dtype=torch.float32, device=device)

    _native_mod().trace_radio_map_planar(
        out_cells.data_ptr(),
        out_contribs.data_ptr(),
        tx_a.data_ptr(),
        pow_p.data_ptr(),
        refl_a.data_ptr(),
        nb.data_ptr(),
        nm.data_ptr(),
        v0.data_ptr(),
        e1.data_ptr(),
        e2.data_ptr(),
        ids.data_ptr(),
        pp.data_ptr(),
        int(num_tx),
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
    return out_cells[:, :num_rays], out_contribs[:, :num_rays]


@_rt_trace_radio_map_planar.register_fake
def _(
    tx_positions,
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
    num_tx = tx_positions.shape[0]
    return (
        plane_params.new_empty((num_tx, num_rays, max_depth), dtype=torch.int32),
        plane_params.new_empty((num_tx, num_rays, max_depth), dtype=torch.float32),
    )


def trace_radio_map_planar(
    bvh: dict[str, Tensor],
    tx_positions: Tensor,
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
    """Fused multi-TX multi-bounce specular planar radio-map kernel with on-chip Fibonacci rays."""
    dev = plane_params.device
    tx_f = tx_positions.reshape(-1, 3).to(dtype=torch.float32, device=dev).contiguous()
    if power is None:
        pow_f = torch.ones(1, dtype=torch.float32, device=dev)
        iso_power = 1
    else:
        pow_f = power.reshape(tx_f.shape[0], num_rays).to(dtype=torch.float32, device=dev).contiguous()
        iso_power = 0
    refl_f = obj_refl.reshape(-1).to(dtype=torch.float32, device=dev).contiguous()
    pp_f = plane_params.reshape(17).to(dtype=torch.float32, device=dev).contiguous()
    max_obj_id = max(int(refl_f.shape[0]) - 1, 0)
    return _rt_trace_radio_map_planar(
        tx_f,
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


# An older extension can still use the tensor implementation of cell projection.
HAS_PLANAR_PROJECTION = hasattr(_native_mod(), "project_planar_cells")
HAS_CUDA_PLANAR_PROJECTION = HAS_PLANAR_PROJECTION and _native.HAS_CUDA


@torch.library.custom_op("sionna_rs::rt_project_planar_cells", mutates_args=())
def project_planar_cells(
    origins: Tensor,
    dirs: Tensor,
    next_hit: Tensor,
    power: Tensor,
    sites: Tensor,
    center: Tensor,
    rotation: Tensor,
    cell_size: Tensor,
    *,
    num_tx: int,
    nx: int,
    ny: int,
    coefficient: float,
    polarized: bool,
) -> tuple[Tensor, Tensor]:
    """Return one flat int64 cell index and float32 contribution per ray.

    For inference only. Invalid intersections contribute zero to a valid cell,
    so the caller can scatter all rows without compacting a mask on the host.
    """
    if origins.ndim != 2:
        raise ValueError("Expected origins with shape [rays, 3]")
    n = origins.shape[0]
    device = origins.device
    tensors = origins, dirs, next_hit, power, sites, center, rotation, cell_size
    shapes = (n, 3), (n, 3), (n,), (n,), (n,), (3,), (3, 3), (2,)
    for i, (tensor, shape) in enumerate(zip(tensors, shapes, strict=True)):
        if tensor.device != device or tensor.shape != shape or tensor.layout != torch.strided:
            raise ValueError(f"Expected strided input {i} on {device} with shape {shape}")
        expected = torch.int64 if i == 4 else torch.float32
        if tensor.dtype != expected:
            raise TypeError(f"Expected {expected} for input {i}")
    if min(nx, ny, num_tx) < 1:
        raise ValueError("nx, ny and num_tx must be positive")

    # The final CUDA block clamps reads and writes into the output padding.
    block = block_rows(origins)
    m = n + (-n % block)
    indices = sites.new_empty(m)
    contributions = power.new_empty(m)
    if n:
        inputs = [aligned(t) for t in tensors]
        _native_mod().project_planar_cells(
            indices.data_ptr(), contributions.data_ptr(), *(t.data_ptr() for t in inputs),
            n, num_tx, nx, ny, coefficient, polarized, *raw(origins),
        )
    return indices[:n], contributions[:n]


@project_planar_cells.register_fake
def _(
    origins, dirs, next_hit, power, sites, center, rotation, cell_size, *,
    num_tx, nx, ny, coefficient, polarized,
):
    return sites.new_empty(sites.shape), power.new_empty(power.shape)

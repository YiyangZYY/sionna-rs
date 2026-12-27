"""PyTorch wrapper around `sionna_rs._native.rt.path_solvers`."""

from __future__ import annotations

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import aligned, raw


@torch.library.custom_op("sionna_rs::rt_trace_sb_chains", mutates_args=())
def _rt_trace_sb_chains(
    tx_positions: Tensor,
    node_bounds: Tensor,
    node_meta: Tensor,
    tri_v0: Tensor,
    tri_e1: Tensor,
    tri_e2: Tensor,
    num_rays: int,
    max_depth: int,
) -> Tensor:
    dev = node_bounds.device
    num_tx = tx_positions.shape[0]
    num_nodes = node_bounds.shape[0]
    num_tris = tri_v0.shape[0]
    if num_tx == 0 or num_rays == 0 or max_depth <= 0 or num_nodes == 0 or num_tris == 0:
        return torch.full(
            (num_tx, num_rays, max(max_depth, 0)), -1, dtype=torch.int32, device=dev
        )

    m = ((num_rays + 63) // 64) * 64
    out_tris = torch.empty((num_tx, m, max_depth), dtype=torch.int32, device=dev)
    tx_a = aligned(tx_positions)
    nb = aligned(node_bounds)
    nm = aligned(node_meta)
    v0 = aligned(tri_v0)
    e1 = aligned(tri_e1)
    e2 = aligned(tri_e2)
    _native.rt.path_solvers.trace_sb_chains(
        out_tris.data_ptr(),
        tx_a.data_ptr(),
        nb.data_ptr(),
        nm.data_ptr(),
        v0.data_ptr(),
        e1.data_ptr(),
        e2.data_ptr(),
        int(num_tx),
        m,
        int(num_rays),
        num_nodes,
        num_tris,
        int(max_depth),
        *raw(nb),
    )
    return out_tris[:, :num_rays]


@_rt_trace_sb_chains.register_fake
def _(
    tx_positions,
    node_bounds,
    node_meta,
    tri_v0,
    tri_e1,
    tri_e2,
    num_rays,
    max_depth,
):
    return node_bounds.new_empty(
        (tx_positions.shape[0], num_rays, max(max_depth, 0)), dtype=torch.int32
    )


def trace_sb_chains(
    bvh: dict[str, Tensor],
    tx_positions: Tensor,
    *,
    num_rays: int,
    max_depth: int,
) -> Tensor:
    """Trace `num_rays` specular bounce chains for all `tx_positions [T, 3]` in one launch.

    Returns packed BVH triangle indices `[T, num_rays, max_depth]` int32 (`-1` on miss).
    """
    dev = bvh["node_bounds"].device
    tx_f = tx_positions.reshape(-1, 3).to(dtype=torch.float32, device=dev).contiguous()
    return _rt_trace_sb_chains(
        tx_f,
        bvh["node_bounds"],
        bvh["node_meta"],
        bvh["tri_v0"],
        bvh["tri_e1"],
        bvh["tri_e2"],
        int(num_rays),
        int(max_depth),
    )


def trace_paths(
    bvh: dict[str, Tensor],
    tx_positions: Tensor,
    rx_positions: Tensor,
    *,
    max_depth: int = 3,
    num_samples: int = 100_000,
    max_paths_per_pair: int = 1024,
    los: bool = True,
    specular_reflection: bool = True,
    diffuse_reflection: bool = False,
    refraction: bool = True,
) -> dict[str, Tensor]:
    """Run Shoot-and-Bounce + Image Method path finding on `bvh`.

    For specular-only GPU ray budgets of at least 1024 samples, runs the
    Shoot-and-Bounce stage in the fused `cutile-rs` GPU megakernel (`trace_sb_chains`)
    and refines only the deduplicated candidate chains with the Rust Image Method.
    """
    dev = tx_positions.device
    tx_cpu = tx_positions.detach().to(dtype=torch.float32, device="cpu").contiguous()
    rx_cpu = rx_positions.detach().to(dtype=torch.float32, device="cpu").contiguous()
    num_tx = tx_cpu.shape[0]
    num_rx = rx_cpu.shape[0]

    cpu_bvh = bvh.get("_cpu")
    if cpu_bvh is not None:
        nb = cpu_bvh["node_bounds"]
        nm = cpu_bvh["node_meta"]
        v0 = cpu_bvh["tri_v0"]
        e1 = cpu_bvh["tri_e1"]
        e2 = cpu_bvh["tri_e2"]
        ids = cpu_bvh["tri_ids"]
    else:
        nb = bvh["node_bounds"].detach().to(dtype=torch.float32, device="cpu").contiguous()
        nm = bvh["node_meta"].detach().to(dtype=torch.int32, device="cpu").contiguous()
        v0 = bvh["tri_v0"].detach().to(dtype=torch.float32, device="cpu").contiguous()
        e1 = bvh["tri_e1"].detach().to(dtype=torch.float32, device="cpu").contiguous()
        e2 = bvh["tri_e2"].detach().to(dtype=torch.float32, device="cpu").contiguous()
        ids = bvh["tri_ids"].detach().to(dtype=torch.int32, device="cpu").contiguous()

    use_gpu_sb = (
        dev.type == "cuda"
        and bvh["node_bounds"].is_cuda
        and max_depth >= 1
        and num_samples >= 1024
        and specular_reflection
        and not diffuse_reflection
        and not refraction
        and v0.shape[0] > 0
    )

    if use_gpu_sb:
        raw_chains = trace_sb_chains(
            bvh, tx_positions, num_rays=num_samples, max_depth=max_depth
        )
        # Deduplicate candidate triangle chains on GPU before D2H copy + Image Method.
        # Packs up to 3 triangle indices (< 2^20) into one int64 key so `torch.unique`
        # shrinks 500k rays down to a few hundred unique chains in ~2-3 ms.
        if max_depth <= 3 and v0.shape[0] < (1 << 20):
            c64 = raw_chains.to(torch.int64) + 1  # [T, R, D], 0 == miss (-1)
            keys = c64[:, :, 0]
            if max_depth >= 2:
                keys = keys | (c64[:, :, 1] << 21)
            if max_depth >= 3:
                keys = keys | (c64[:, :, 2] << 42)
            mask21 = (1 << 21) - 1
            uniq_list = []
            max_u = 1
            for t in range(num_tx):
                u_keys = torch.unique(keys[t])
                u_cols = [(u_keys & mask21) - 1]
                if max_depth >= 2:
                    u_cols.append(((u_keys >> 21) & mask21) - 1)
                if max_depth >= 3:
                    u_cols.append(((u_keys >> 42) & mask21) - 1)
                u_mat = torch.stack(u_cols, dim=-1).to(torch.int32)
                uniq_list.append(u_mat)
                if u_mat.shape[0] > max_u:
                    max_u = u_mat.shape[0]
            gpu_chains = torch.full((num_tx, max_u, max_depth), -1, dtype=torch.int32)
            for t, u_mat in enumerate(uniq_list):
                gpu_chains[t, : u_mat.shape[0]] = u_mat.to(device="cpu")
            gpu_chains = gpu_chains.contiguous()
            refined_rays = max_u
        else:
            gpu_chains = raw_chains.to(device="cpu", dtype=torch.int32).contiguous()
            refined_rays = int(num_samples)

        verts_l, norms_l, objs_l, inter_l, valid_l, max_paths = (
            _native.rt.path_solvers.refine_gpu_sb(
                nb.data_ptr(),
                nm.data_ptr(),
                v0.data_ptr(),
                e1.data_ptr(),
                e2.data_ptr(),
                ids.data_ptr(),
                nb.shape[0],
                v0.shape[0],
                tx_cpu.data_ptr(),
                num_tx,
                rx_cpu.data_ptr(),
                num_rx,
                gpu_chains.data_ptr(),
                refined_rays,
                int(max_depth),
                int(max_paths_per_pair),
                bool(los),
            )
        )
    else:
        verts_l, norms_l, objs_l, inter_l, valid_l, max_paths = (
            _native.rt.path_solvers.trace_paths(
                nb.data_ptr(),
                nm.data_ptr(),
                v0.data_ptr(),
                e1.data_ptr(),
                e2.data_ptr(),
                ids.data_ptr(),
                nb.shape[0],
                v0.shape[0],
                tx_cpu.data_ptr(),
                num_tx,
                rx_cpu.data_ptr(),
                num_rx,
                int(max_depth),
                int(num_samples),
                int(max_paths_per_pair),
                bool(los),
                bool(specular_reflection),
                bool(diffuse_reflection),
                bool(refraction),
            )
        )

    if max_paths == 0:
        return {
            "vertices": torch.empty((num_rx, num_tx, max_depth, 0, 3), dtype=torch.float32, device=dev),
            "normals": torch.empty((num_rx, num_tx, max_depth, 0, 3), dtype=torch.float32, device=dev),
            "objects": torch.empty((num_rx, num_tx, max_depth, 0), dtype=torch.int32, device=dev),
            "interactions": torch.empty((num_rx, num_tx, max_depth, 0), dtype=torch.int32, device=dev),
            "valid": torch.empty((num_rx, num_tx, 0), dtype=torch.bool, device=dev),
        }

    vertices = torch.tensor(verts_l, dtype=torch.float32, device=dev).reshape(
        num_rx, num_tx, max_depth, max_paths, 3
    )
    normals = torch.tensor(norms_l, dtype=torch.float32, device=dev).reshape(
        num_rx, num_tx, max_depth, max_paths, 3
    )
    objects = torch.tensor(objs_l, dtype=torch.int32, device=dev).reshape(
        num_rx, num_tx, max_depth, max_paths
    )
    interactions = torch.tensor(inter_l, dtype=torch.int32, device=dev).reshape(
        num_rx, num_tx, max_depth, max_paths
    )
    valid = torch.tensor(list(valid_l), dtype=torch.uint8, device=dev).to(torch.bool).reshape(
        num_rx, num_tx, max_paths
    )
    return {
        "vertices": vertices,
        "normals": normals,
        "objects": objects,
        "interactions": interactions,
        "valid": valid,
    }

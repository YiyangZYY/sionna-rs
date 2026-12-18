"""PyTorch wrapper around `sionna_rs._native.rt.path_solvers`."""

from __future__ import annotations

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import aligned, raw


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
    _native.rt.path_solvers.trace_sb_chains(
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

    For large specular-only GPU ray budgets (`num_samples >= 32_768`), runs the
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
        and num_samples >= 32_768
        and specular_reflection
        and not diffuse_reflection
        and not refraction
        and v0.shape[0] > 0
    )

    if use_gpu_sb:
        gpu_chains = torch.stack(
            [
                trace_sb_chains(
                    bvh, tx_cpu[t], num_rays=num_samples, max_depth=max_depth
                )
                for t in range(num_tx)
            ],
            dim=0,
        ).to(device="cpu", dtype=torch.int32).contiguous()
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
                int(num_samples),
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

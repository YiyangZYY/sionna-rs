"""Pack first-order diffraction paths for Sionna RT 2.2.1's path solver."""

import torch

from ..constants import InteractionType
from ..utils.wedges import diffraction_paths, wedges


def append_diffraction(scene, traced, txs, rxs, cap, edge_diffraction):
    """Append visible edges in mesh order after the existing paths on each link."""
    geometry = wedges(scene, edge_diffraction=edge_diffraction)
    targets = torch.stack([rx.position for rx in rxs])
    valid = traced["valid"]
    counts = valid.sum(-1)
    additions = []
    for t, tx in enumerate(txs):
        paths = diffraction_paths(scene, tx.position, targets, geometry=geometry)
        # Geometry is ordered by target, so subtract each group's starting row.
        rx = paths.target
        per_rx = torch.bincount(rx, minlength=len(rxs))
        starts = per_rx.cumsum(0) - per_rx
        slot = counts[rx, t] + torch.arange(len(rx), device=rx.device) - starts[rx]
        keep = (slot < cap).nonzero().flatten()
        if len(keep):
            additions.append((t, paths, keep, slot[keep]))
            counts[:, t] += per_rx
    if not additions:
        return traced

    width = min(cap, int(counts.max()))
    depth = max(1, traced["vertices"].shape[2])
    shape = (len(rxs), len(txs), depth, width)
    # Compact valid slots before inserting new paths. Retain the scene precision
    # for the analytic diffraction point even though the BVH uses float32.
    r, t, p = valid.nonzero(as_tuple=True)
    slot = valid.long().cumsum(-1)[r, t, p] - 1
    out = {}
    for key in ("vertices", "normals", "objects", "interactions"):
        old = traced[key]
        if key in ("vertices", "normals"):
            data = old.new_zeros((*shape, 3), dtype=scene.dtype)
        else:
            data = old.new_full(shape, -1 if key == "objects" else 0)
        data[r, t, :old.shape[2], slot] = old[r, t, :, p].to(data)
        out[key] = data

    out["valid"] = torch.arange(width, device=valid.device) < counts[..., None]
    for key in ("wedge_nn", "wedge_edge"):
        out[key] = out["vertices"].new_zeros((*out["valid"].shape, 3))
    for t, paths, keep, slot in additions:
        rx = paths.target[keep]
        out["vertices"][rx, t, 0, slot] = paths.point[keep]
        out["normals"][rx, t, 0, slot] = paths.n0[keep]
        out["objects"][rx, t, 0, slot] = paths.object_id[keep].to(out["objects"])
        out["interactions"][rx, t, 0, slot] = int(InteractionType.DIFFRACTION)
        out["wedge_nn"][rx, t, slot] = paths.nn[keep]
        out["wedge_edge"][rx, t, slot] = paths.edge[keep]
    return out

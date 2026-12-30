"""Pack single and reflected wedge paths for Sionna RT 2.2.1's path solver."""

import torch

from ..constants import InteractionType
from ..utils.wedges import diffraction_paths, wedges


def append_diffraction(scene, traced, txs, rxs, cap, edge_diffraction, reflected_diffraction):
    """Append visible edges in mesh order after the existing paths on each link."""
    geometry = wedges(scene, edge_diffraction=edge_diffraction)
    targets = torch.stack([rx.position for rx in rxs])
    valid = traced["valid"]
    counts = valid.sum(-1)
    additions = []
    finders = [(diffraction_paths, {})]
    if reflected_diffraction:
        from ..utils.reflected_wedges import _planes, reflected_diffraction_paths

        finders.append((reflected_diffraction_paths, {"planes": _planes(scene)}))
    for finder, options in finders:
        for t, tx in enumerate(txs):
            paths = finder(scene, tx.position, targets, geometry=geometry, **options)
            # Both finders return paths in target order.
            rx = paths.target
            per_rx = torch.bincount(rx, minlength=len(rxs))
            starts = per_rx.cumsum(0) - per_rx
            slot = counts[rx, t] + torch.arange(len(rx), device=rx.device) - starts[rx]
            keep = (slot < cap).nonzero().flatten()
            if len(keep):
                additions.append((t, paths, keep, slot[keep], finder is not diffraction_paths))
                counts[:, t] += per_rx
    if not additions:
        return traced

    width = min(cap, int(counts.max()))
    depth = max(2 if reflected_diffraction else 1, traced["vertices"].shape[2])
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
    for t, paths, keep, slot, reflected in additions:
        rx = paths.target[keep]
        d = 0
        if reflected:
            d = paths.reflection_first[keep].long()
            mirror = (rx, t, 1 - d, slot)
            out["vertices"][mirror] = paths.reflection_point[keep]
            out["normals"][mirror] = paths.reflection_normal[keep]
            out["objects"][mirror] = paths.reflection_object_id[keep].to(out["objects"])
            out["interactions"][mirror] = int(InteractionType.SPECULAR)
        wedge = (rx, t, d, slot)
        out["vertices"][wedge] = paths.point[keep]
        out["normals"][wedge] = paths.n0[keep]
        out["objects"][wedge] = paths.object_id[keep].to(out["objects"])
        out["interactions"][wedge] = int(InteractionType.DIFFRACTION)
        out["wedge_nn"][rx, t, slot] = paths.nn[keep]
        out["wedge_edge"][rx, t, slot] = paths.edge[keep]
    return out

"""Finite wedge geometry and visible first-order diffraction paths.

Follows Sionna RT 2.2.1's `sionna/rt/utils/wedges.py`,
`utils/ray_tracing.py` and `path_solvers/image_method.py`. Enumerate mesh
edges deterministically and solve the Keller cone in axial coordinates.
"""

from dataclasses import dataclass, fields
from functools import cached_property

import torch
from torch import Tensor

from ..constants import EPSILON_FLOAT, MIN_SEGMENT_LENGTH
from .geometry import dot, normalize

_PAIR_BATCH = 65_536


@dataclass
class Wedges:
    """One row per wedge. The tangent n0 × edge points into the first face."""

    origin: Tensor     # [W, 3]
    edge: Tensor       # [W, 3], unit direction
    length: Tensor     # [W], metres
    n0: Tensor         # [W, 3]
    nn: Tensor         # [W, 3]
    object_id: Tensor  # [W], BVH object ID

    @cached_property
    @torch.no_grad()
    def _edge_tree(self):
        """Reuse the spatial index across all links of this geometry snapshot."""
        from .wedge_tree import edge_tree

        return edge_tree(self)


@dataclass
class DiffractionPaths:
    """One row per visible path. The transmitter faces n0."""

    target: Tensor     # [P], row of the input target array
    point: Tensor      # [P, 3], metres
    n0: Tensor         # [P, 3]
    nn: Tensor         # [P, 3]
    edge: Tensor       # [P, 3], unit direction
    object_id: Tensor  # [P]


def _mesh_wedges(obj, scene, edge_diffraction):
    vertices = obj.world_vertices().to(dtype=scene.dtype, device=scene.device)
    faces = obj.faces.to(dtype=torch.long, device=scene.device)
    a, b, c = vertices[faces].unbind(1)
    area = torch.linalg.cross(b - a, c - a).norm(dim=-1)
    faces = faces[area > 0]

    # Some exporters split vertices at sharp shading seams. Weld identical
    # positions for adjacency only, keeping the original geometry for gradients.
    _, vertex_ids = torch.unique(vertices.detach(), dim=0, return_inverse=True)
    start = faces.flatten()
    end = faces.roll(-1, dims=1).flatten()
    other = faces.roll(-2, dims=1).flatten()
    u, v = vertex_ids[start], vertex_ids[end]
    keys = torch.minimum(u, v) * len(vertices) + torch.maximum(u, v)
    keys, order = keys.sort(stable=True)
    _, counts = keys.unique_consecutive(return_counts=True)
    # A non-manifold edge has no unique pair of faces.
    keep = (counts == 2) | ((counts == 1) & edge_diffraction)
    last = counts.cumsum(0)[keep] - 1
    boundary = counts[keep] == 1
    i = order[last - (~boundary).long()]
    j = order[last]

    origin, tip = vertices[start[i]], vertices[end[i]]
    edge = normalize(tip - origin)
    side0 = vertices[other[i]] - origin
    siden = vertices[other[j]] - origin
    n0 = normalize(torch.linalg.cross(edge, side0))
    nn = normalize(torch.linalg.cross(siden, edge))
    # Orient both normals out of the smaller interior angle, independent of
    # winding. Reverse the edge as well so n0 × edge still points into face 0.
    flip = (dot(n0, siden) > 0) & ~boundary
    sign = torch.where(flip[:, None], -1., 1.)
    valid = boundary | (torch.linalg.cross(n0, nn).norm(dim=-1) > EPSILON_FLOAT)
    return Wedges(
        torch.where(flip[:, None], tip, origin)[valid],
        (sign * edge)[valid],
        (tip - origin).norm(dim=-1)[valid],
        (sign * n0)[valid],
        (sign * nn)[valid],
        torch.full_like(i[valid], obj.object_id),
    )


def wedges(scene, *, edge_diffraction=False) -> Wedges:
    """Extract convex wedges in world coordinates, optionally including screen rims.

    Meshes are processed independently. Coplanar seams and collapsed faces
    do not create wedges. A free edge has opposite normals.
    """
    if not isinstance(edge_diffraction, bool):
        raise TypeError("edge_diffraction must be a bool")
    groups = [_mesh_wedges(obj, scene, edge_diffraction)
              for obj in scene.objects.values() if obj.num_faces]
    if not groups:
        xyz = torch.empty(0, 3, dtype=scene.dtype, device=scene.device)
        return Wedges(xyz, xyz, xyz.new_empty(0), xyz, xyz, xyz.new_empty(0, dtype=torch.long))
    return Wedges(*(torch.cat([getattr(g, f.name) for g in groups]) for f in fields(Wedges)))


def _point(w, idx, source, targets):
    """Unfold around the edge. Axial position interpolates by radial distance."""
    origin, edge = w.origin[idx], w.edge[idx]
    s, t = source - origin, targets - origin
    zs, zt = dot(s, edge), dot(t, edge)
    rs = (s - zs[:, None] * edge).norm(dim=-1)
    rt = (t - zt[:, None] * edge).norm(dim=-1)
    radius = rs + rt
    z = zs + (zt - zs) * rs / radius.masked_fill(radius == 0, 1.)
    return origin + z[:, None] * edge, z, rs, rt


@torch.no_grad()
def _visible(scene, w, idx, source, targets):
    point, z, rs, rt = _point(w, idx, source, targets)
    src = source - point
    dst = targets - point
    n0, nn = w.n0[idx], w.nn[idx]
    # An endpoint on the edge axis has no unique Keller cone.
    valid = (z > 0) & (z < w.length[idx]) & (rs > EPSILON_FLOAT) & (rt > EPSILON_FLOAT)
    # Sionna's default includes diffraction in both lit and shadow regions.
    for segment in (src, dst):
        length = segment.norm(dim=-1)
        exterior = torch.maximum(dot(segment, n0), dot(segment, nn))
        valid &= (length > MIN_SEGMENT_LENGTH) & (exterior > EPSILON_FLOAT * length)
    rows = valid.nonzero().flatten()
    if not len(rows):
        return rows
    # Both rays start at the edge. Exclude their endpoints from the BVH test.
    blocked = scene.trace_occluded(point[rows], src[rows], t_min=1e-4, t_max=1. - 1e-4)
    blocked |= scene.trace_occluded(point[rows], dst[rows], t_min=1e-4, t_max=1. - 1e-4)
    return rows[~blocked]


def diffraction_paths(
    scene, tx_position, targets, *, edge_diffraction=False, geometry: Wedges | None = None,
) -> DiffractionPaths:
    """Trace a single TX to [N, 3] targets in target order.

    Candidate storage is bounded even for large grids. Only visible paths
    participate in autograd. Visibility and topology are discrete. To reuse
    extraction for an unchanged scene, pass the result of `wedges` as
    `geometry`. The supplied geometry already determines free-edge inclusion.
    """
    source = torch.as_tensor(tx_position, dtype=scene.dtype, device=scene.device)
    targets = torch.as_tensor(targets, dtype=scene.dtype, device=scene.device)
    if source.shape != (3,) or targets.ndim != 2 or targets.shape[1] != 3:
        raise ValueError("Expected tx_position [3] and targets [N, 3]")
    w = geometry if geometry is not None else wedges(scene, edge_diffraction=edge_diffraction)
    count = len(w.length)
    total = count * len(targets)
    visible = []
    for start in range(0, total, _PAIR_BATCH):
        pairs = torch.arange(start, min(start + _PAIR_BATCH, total), device=scene.device)
        target, idx = pairs // count, pairs % count
        keep = _visible(scene, w, idx, source, targets[target])
        if len(keep):
            visible.append(pairs[keep])
    if not visible:
        ids = w.object_id[:0]
        xyz = w.origin[:0]
        return DiffractionPaths(ids, xyz, xyz, xyz, xyz, ids)

    pairs = torch.cat(visible)
    target, idx = pairs // count, pairs % count
    point, _, _, _ = _point(w, idx, source, targets[target])
    n0, nn = w.n0[idx], w.nn[idx]
    swap = (dot(source - point, n0) <= 0)[:, None]
    return DiffractionPaths(
        target, point, torch.where(swap, nn, n0), torch.where(swap, n0, nn),
        torch.where(swap, -w.edge[idx], w.edge[idx]), w.object_id[idx],
    )

"""One specular reflection and one diffraction in either propagation order.

Follows Sionna RT 2.2.1's `sionna/rt/path_solvers/image_method.py`. With one
mirror the image construction reduces to reflecting the endpoint adjacent
to that mirror. Only the three physical segments require visibility tests.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from ..constants import EPSILON_FLOAT, MIN_SEGMENT_LENGTH
from .geometry import dot, normalize
from .wedges import DiffractionPaths, Wedges, _point

_PAIR_BATCH = 65_536
_RAY_OFFSET = 1e-4  # metres, smaller than the minimum physical segment


@dataclass
class ReflectedDiffractionPaths(DiffractionPaths):
    """Wedge data and a finite mirror hit for each visible two-event path."""

    reflection_point: Tensor      # [P, 3]
    reflection_normal: Tensor     # [P, 3], toward the incoming endpoint
    reflection_object_id: Tensor  # [P]
    reflection_first: Tensor      # [P], True for TX -> mirror -> wedge -> RX


@torch.no_grad()
def _planes(scene):
    """Canonical plane equations and a lookup by original BVH primitive ID."""
    bvh = scene.bvh
    normals = torch.linalg.cross(bvh["tri_e1"], bvh["tri_e2"])
    valid = normals.norm(dim=-1) > 0
    normals = normalize(normals[valid].to(scene.dtype))
    if not len(normals):
        return normals.new_empty((0, 4)), normals.new_empty(0, dtype=torch.long)
    # Opposite windings on a plane must lead to a single image.
    axis = normals.abs().argmax(dim=-1, keepdim=True)
    normals = torch.where(normals.gather(1, axis) < 0., -normals, normals)
    offset = dot(normals, bvh["tri_v0"][valid].to(scene.dtype))
    planes, inverse = torch.unique(torch.cat((normals, offset[:, None]), dim=1),
                                   dim=0, return_inverse=True)
    # A hit must belong to the specific plane tested. This also handles
    # triangles sharing an object ID but lying on different faces.
    primitive = bvh["tri_ids"][:, 1].long()
    lookup = torch.full_like(primitive, -1)
    lookup[primitive[valid]] = inverse
    return planes, lookup


def _intersections(w, idx, plane, a, b):
    """Solve A -> mirror -> wedge -> B. Reversing A and B gives the other order."""
    normal, offset = plane[:, :3], plane[:, 3]
    da = dot(a, normal) - offset
    image = a - 2. * da[:, None] * normal
    point, z, rs, rt = _point(w, idx, image, b)
    # Intersect image -> wedge with the plane. A and the wedge must be
    # strictly on the same side, excluding reflections on the wedge itself.
    dw = dot(point, normal) - offset
    denominator = da + dw
    fraction = da / denominator.masked_fill(denominator == 0, 1.)
    mirror = image + fraction[:, None] * (point - image)
    normal = torch.where((da > 0)[:, None], normal, -normal)
    valid = (da * dw > 0) & (dw.abs() > EPSILON_FLOAT) & (da.abs() > EPSILON_FLOAT)
    valid &= (z > 0) & (z < w.length[idx]) & (rs > EPSILON_FLOAT) & (rt > EPSILON_FLOAT)
    return point, mirror, normal, valid


def _unpack(rows, w, planes, source, targets):
    # The flattened order is [target, order, wedge, plane].
    plane = rows % len(planes)
    rows = rows // len(planes)
    idx = rows % len(w.length)
    rows = rows // len(w.length)
    first, target = rows % 2 == 0, rows // 2
    a = torch.where(first[:, None], source, targets[target])
    b = torch.where(first[:, None], targets[target], source)
    return target, first, idx, plane, a, b


@torch.no_grad()
def _visible(scene, w, planes, lookup, rows, source, targets):
    _, _, idx, plane, a, b = _unpack(rows, w, planes, source, targets)
    point, mirror, _, valid = _intersections(w, idx, planes[plane], a, b)
    n0, nn = w.n0[idx], w.nn[idx]
    for segment in (mirror - point, b - point):
        length = segment.norm(dim=-1)
        exterior = torch.maximum(dot(segment, n0), dot(segment, nn))
        valid &= (length > MIN_SEGMENT_LENGTH) & (exterior > EPSILON_FLOAT * length)
    distance = (mirror - a).norm(dim=-1)
    keep = (valid & (distance > MIN_SEGMENT_LENGTH)).nonzero().flatten()
    if not len(keep):
        return rows[:0], rows[:0]

    # The closest hit checks both occlusion on A -> mirror and membership
    # in a real triangle. A mathematical plane alone has infinite support.
    direction = (mirror[keep] - a[keep]) / distance[keep, None]
    hit, _, ids, _ = scene.trace_closest(a[keep], direction, t_min=_RAY_OFFSET)
    same = (ids[:, 1] >= 0) & (lookup[ids[:, 1].long()] == plane[keep])
    same &= torch.isclose(hit.to(distance), distance[keep], atol=_RAY_OFFSET, rtol=1e-5)
    keep = keep[same]
    if not len(keep):
        return rows[:0], rows[:0]

    # Exclude a fixed distance at each endpoint rather than dropping a
    # fraction of long links near the wedge or the reflecting surface.
    visible = torch.ones_like(keep, dtype=torch.bool)
    for end in (mirror, b):
        segment = end[keep] - point[keep]
        offset = _RAY_OFFSET * normalize(segment)
        visible &= ~scene.trace_occluded(point[keep] + offset, segment - 2. * offset,
                                         t_min=0., t_max=1.)
    return rows[keep[visible]], ids[same, 0][visible].long()


def reflected_diffraction_paths(
    scene, tx_position, targets, *, geometry: Wedges, planes=None,
) -> ReflectedDiffractionPaths:
    """Return paths in target order using wedges from the same scene.

    For N targets, W wedges and M distinct planes, both orders require
    2*N*W*M candidates. Process bounded batches and rebuild only the P
    accepted paths for autograd. The BVH and mirror planes stay fixed.
    Pass `planes=_planes(scene)` to reuse the plane table across TXs.
    """
    source = torch.as_tensor(tx_position, dtype=scene.dtype, device=scene.device)
    targets = torch.as_tensor(targets, dtype=scene.dtype, device=scene.device)
    if source.shape != (3,) or targets.ndim != 2 or targets.shape[1] != 3:
        raise ValueError("Expected tx_position [3] and targets [N, 3]")
    w = geometry
    planes, lookup = _planes(scene) if planes is None else planes
    total = 2 * len(targets) * len(w.length) * len(planes)
    accepted = []
    for start in range(0, total, _PAIR_BATCH):
        rows = torch.arange(start, min(start + _PAIR_BATCH, total), device=scene.device)
        ids, objects = _visible(scene, w, planes, lookup, rows, source, targets)
        if len(ids):
            accepted.append((ids, objects))
    if not accepted:
        ids, xyz = w.object_id[:0], w.origin[:0]
        return ReflectedDiffractionPaths(ids, xyz, xyz, xyz, xyz, ids, xyz, xyz, ids, ids.bool())

    rows, objects = (torch.cat(parts) for parts in zip(*accepted, strict=True))
    target, first, idx, plane, a, b = _unpack(rows, w, planes, source, targets)
    point, mirror, normal, _ = _intersections(w, idx, planes[plane], a, b)
    n0, nn = w.n0[idx], w.nn[idx]
    previous = torch.where(first[:, None], mirror, source)
    swap = (dot(previous - point, n0) <= 0)[:, None]
    return ReflectedDiffractionPaths(
        target, point, torch.where(swap, nn, n0), torch.where(swap, n0, nn),
        torch.where(swap, -w.edge[idx], w.edge[idx]), w.object_id[idx],
        mirror, normal, objects, first,
    )

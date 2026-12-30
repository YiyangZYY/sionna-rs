"""One specular reflection and one diffraction in either propagation order.

Follows Sionna RT 2.2.1's `sionna/rt/path_solvers/image_method.py`. With one
mirror the image construction reduces to reflecting the endpoint adjacent
to that mirror. Only the three physical segments require visibility tests.
"""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

from ..constants import EPSILON_FLOAT, MIN_SEGMENT_LENGTH
from .geometry import dot, normalize
from .wedges import DiffractionPaths, Wedges, _point

_PAIR_BATCH = 65_536
_TREE_THRESHOLD = 16_384
_RAY_OFFSET = 1e-4  # metres, smaller than the minimum physical segment


@dataclass
class ReflectedDiffractionPaths(DiffractionPaths):
    """Wedge data and a finite mirror hit for each visible two-event path."""

    reflection_point: Tensor      # [P, 3]
    reflection_normal: Tensor     # [P, 3], toward the incoming endpoint
    reflection_object_id: Tensor  # [P]
    reflection_first: Tensor      # [P], True for TX -> mirror -> wedge -> RX


class _PlaneTable(NamedTuple):
    equations: Tensor  # [M, 4], unit normals and signed offsets
    lookup: Tensor     # [F], original BVH primitive ID -> plane
    lower: Tensor      # [M, 3], union of all triangle bounding boxes on each plane
    upper: Tensor      # [M, 3]


@torch.no_grad()
def _planes(scene) -> _PlaneTable:
    """Build one finite bounding box per canonical reflection plane."""
    bvh = scene.bvh
    normals = torch.linalg.cross(bvh["tri_e1"], bvh["tri_e2"])
    valid = normals.norm(dim=-1) > 0
    normals = normalize(normals[valid].to(scene.dtype))
    if not len(normals):
        return _PlaneTable(normals.new_empty((0, 4)), normals.new_empty(0, dtype=torch.long),
                           normals, normals)
    # Opposite windings on a plane must lead to a single image.
    axis = normals.abs().argmax(dim=-1, keepdim=True)
    normals = torch.where(normals.gather(1, axis) < 0., -normals, normals)
    a = bvh["tri_v0"][valid].to(scene.dtype)
    offset = dot(normals, a)
    planes, inverse = torch.unique(torch.cat((normals, offset[:, None]), dim=1),
                                   dim=0, return_inverse=True)
    # A hit must belong to the specific plane tested. This also handles
    # triangles sharing an object ID but lying on different faces.
    primitive = bvh["tri_ids"][:, 1].long()
    lookup = torch.full_like(primitive, -1)
    lookup[primitive[valid]] = inverse
    b, c = (a + bvh[field][valid].to(a) for field in ("tri_e1", "tri_e2"))
    lower = a.new_full((len(planes), 3), torch.inf)
    upper = a.new_full((len(planes), 3), -torch.inf)
    index = inverse[:, None].expand_as(a)
    lower.scatter_reduce_(0, index, a.minimum(b).minimum(c), "amin")
    upper.scatter_reduce_(0, index, a.maximum(b).maximum(c), "amax")
    return _PlaneTable(planes, lookup, lower, upper)


def _exterior(w, idx, lower, upper, padding):
    """Can any point of the box be outside either wedge face?"""
    # Each normal is perpendicular to the edge, so the face half-space
    # test does not depend on the stationary point along the edge.
    origin = w.origin[idx]
    exterior = torch.zeros_like(idx, dtype=torch.bool)
    for normal in (w.n0[idx], w.nn[idx]):
        farthest = torch.where(normal >= 0, upper, lower)
        exterior |= dot(farthest - origin, normal) >= -padding
    return exterior


def _image_bounds(planes, lower, upper):
    """Enclose the reflection of the terminal box in each candidate plane."""
    normal, offset = planes[:, :3], planes[:, 3]
    center, radius = (lower + upper) * .5, (upper - lower) * .5
    image = center - 2. * (dot(center, normal) - offset)[:, None] * normal
    # The reflected box is rotated. Project its half-axes onto world XYZ.
    identity = torch.eye(3, dtype=planes.dtype, device=planes.device)
    reflection = identity - 2. * normal[:, :, None] * normal[:, None, :]
    extent = (reflection.abs() * radius).sum(-1)
    return image - extent, image + extent


def _use_tree(w, table):
    # On CUDA each level requires compaction and more kernel launches.
    # Keep a single batch of wedge/plane pairs in the flat search.
    threshold = 4 * _TREE_THRESHOLD if w.length.is_cuda else _TREE_THRESHOLD
    return len(w.length) * len(table.equations) >= threshold


def _spatial_batches(w, table, source, targets, padding):
    """Separate the two orders so a distant TX never inflates the RX box."""
    from .wedge_tree import mirror_pairs

    tree = w._edge_tree
    lower, upper = targets.amin(0), targets.amax(0)
    count = len(table.equations)
    for order, (a, b, c, d) in enumerate(((source, source, lower, upper),
                                          (lower, upper, source, source))):
        image_min, image_max = _image_bounds(table.equations, a, b)
        idx = torch.arange(len(w.length), device=source.device)
        exterior = _exterior(w, idx, c, d, padding)
        for edge, plane in mirror_pairs(tree, table.lower - padding, table.upper + padding,
                                        image_min, image_max, _PAIR_BATCH):
            valid = exterior[edge] & _exterior(w, edge, table.lower[plane], table.upper[plane], padding)
            pairs = (edge * count + plane)[valid]
            if not len(pairs):
                continue
            size = len(targets) * len(pairs)
            for start in range(0, size, _PAIR_BATCH):
                tile = torch.arange(start, min(start + _PAIR_BATCH, size), device=source.device)
                index = 2 * (tile // len(pairs)) + order
                yield index * (len(w.length) * count) + pairs[tile % len(pairs)]


@torch.no_grad()
def _candidate_batches(w, table, source, targets):
    """Cull wedge/plane pairs once, then expand over targets in bounded chunks."""
    count = len(table.equations)
    if not count or not len(w.length) or not len(targets):
        return
    lower = targets.amin(0).minimum(source)
    upper = targets.amax(0).maximum(source)
    # Allow for float32 BVH reconstruction and nearly grazing incidence.
    scale = torch.stack((lower.abs().amax(), upper.abs().amax(),
                         table.lower.abs().amax(), table.upper.abs().amax())).amax()
    padding = _RAY_OFFSET + 8 * EPSILON_FLOAT * scale
    if _use_tree(w, table):
        yield from _spatial_batches(w, table, source, targets, padding)
        return
    idx = torch.arange(len(w.length), device=source.device)
    # One of the physical endpoints must see the wedge directly.
    idx = idx[_exterior(w, idx, lower, upper, padding)]
    image_min, image_max = _image_bounds(table.equations, lower, upper)
    tip = w.origin + w.length[:, None] * w.edge
    edge_min, edge_max = tip.minimum(w.origin), tip.maximum(w.origin)
    total = len(idx) * count
    for start in range(0, total, _PAIR_BATCH):
        pairs = torch.arange(start, min(start + _PAIR_BATCH, total), device=source.device)
        edge, plane = idx[pairs // count], pairs % count
        # The other wedge neighbour is on a finite mirror. Reject it if
        # the whole mirror is inside both of the wedge's face half-spaces.
        lo, hi = table.lower[plane], table.upper[plane]
        valid = _exterior(w, edge, lo, hi, padding)
        # Every reflection lies on a line segment between a terminal image
        # and a point on the finite wedge. Their joint bounds must overlap
        # the mirror in every world coordinate.
        valid &= (image_min[plane].minimum(edge_min[edge]) <= hi + padding).all(-1)
        valid &= (image_max[plane].maximum(edge_max[edge]) >= lo - padding).all(-1)
        pairs = (edge * count + plane)[valid]
        if not len(pairs):
            continue
        size = 2 * len(targets) * len(pairs)
        for offset in range(0, size, _PAIR_BATCH):
            tile = torch.arange(offset, min(offset + _PAIR_BATCH, size), device=source.device)
            # Reconstruct the original [target, order, wedge, plane] index.
            yield (tile // len(pairs)) * (len(w.length) * count) + pairs[tile % len(pairs)]


def _inside_mirror(table, plane, mirror, distance):
    # Match the tolerance used for the subsequent closest-hit distance.
    # Distances are in metres and the BVH itself uses float32.
    padding = _RAY_OFFSET + 1e-5 * distance + EPSILON_FLOAT * mirror.abs().amax(dim=-1)
    inside = (mirror >= table.lower[plane] - padding[:, None])
    inside &= (mirror <= table.upper[plane] + padding[:, None])
    return inside.all(dim=-1)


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
def _visible(scene, w, table, rows, source, targets):
    planes = table.equations
    _, _, idx, plane, a, b = _unpack(rows, w, planes, source, targets)
    point, mirror, _, valid = _intersections(w, idx, planes[plane], a, b)
    n0, nn = w.n0[idx], w.nn[idx]
    for segment in (mirror - point, b - point):
        length = segment.norm(dim=-1)
        exterior = torch.maximum(dot(segment, n0), dot(segment, nn))
        valid &= (length > MIN_SEGMENT_LENGTH) & (exterior > EPSILON_FLOAT * length)
    distance = (mirror - a).norm(dim=-1)
    valid &= _inside_mirror(table, plane, mirror, distance)
    keep = (valid & (distance > MIN_SEGMENT_LENGTH)).nonzero().flatten()
    if not len(keep):
        return rows[:0], rows[:0]

    # The closest hit checks both occlusion on A -> mirror and membership
    # in a real triangle. A mathematical plane alone has infinite support.
    direction = (mirror[keep] - a[keep]) / distance[keep, None]
    hit, _, ids, _ = scene.trace_closest(a[keep], direction, t_min=_RAY_OFFSET)
    same = (ids[:, 1] >= 0) & (table.lookup[ids[:, 1].long()] == plane[keep])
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

    For N targets, W wedges and M distinct planes, both orders examine
    at most 2*N*W*M candidates. Process bounded batches and rebuild only the P
    accepted paths for autograd. The BVH and mirror planes stay fixed.
    Pass `planes=_planes(scene)` to reuse the plane table across TXs.
    """
    return next(_path_batches(scene, tx_position, targets, geometry, planes))


def _path_batches(scene, tx_position, targets, geometry, planes, *, stream=False):
    """Release accepted paths in bounded groups for map power accumulation."""
    source = torch.as_tensor(tx_position, dtype=scene.dtype, device=scene.device)
    targets = torch.as_tensor(targets, dtype=scene.dtype, device=scene.device)
    if source.shape != (3,) or targets.ndim != 2 or targets.shape[1] != 3:
        raise ValueError("Expected tx_position [3] and targets [N, 3]")
    w = geometry
    table = _planes(scene) if planes is None else planes
    accepted = []
    pending = 0
    for rows in _candidate_batches(w, table, source, targets):
        ids, objects = _visible(scene, w, table, rows, source, targets)
        if not len(ids):
            continue
        if stream and pending + len(ids) > _PAIR_BATCH:
            yield _paths(w, table, source, targets, accepted)
            accepted = []
            pending = 0
        accepted.append((ids, objects))
        pending += len(ids)
    if accepted:
        yield _paths(w, table, source, targets, accepted)
    elif not stream:
        ids, xyz = w.object_id[:0], w.origin[:0]
        yield ReflectedDiffractionPaths(ids, xyz, xyz, xyz, xyz, ids, xyz, xyz, ids, ids.bool())


def _paths(w, table, source, targets, accepted):
    rows, objects = (torch.cat(parts) for parts in zip(*accepted, strict=True))
    # Different pair batches can contain the same target. Preserve the
    # original order even when the path budget truncates an individual link.
    if len(accepted) > 1 or _use_tree(w, table):
        rows, order = rows.sort()
        objects = objects[order]
    planes = table.equations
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

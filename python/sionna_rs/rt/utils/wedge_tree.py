"""Conservative spatial search for Sionna RT image-method mirror/wedge pairs.

For any physical reflection, the finite mirror must intersect a segment
between an image point and a point on a finite edge. Test that condition
against a tree of edge boxes before constructing individual paths.
"""

import torch


def _spatial_order(points):
    """Interleave 10 bits per axis to keep nearby edges together (Morton order)."""
    lower = points.amin(0)
    span = (points.amax(0) - lower).clamp_min(1e-6)
    key = ((points - lower) / span * 1023).long()
    for shift, mask in ((16, 0x030000FF), (8, 0x0300F00F), (4, 0x030C30C3), (2, 0x09249249)):
        key = (key | (key << shift)) & mask
    return (key[:, 0] | (key[:, 1] << 1) | (key[:, 2] << 2)).argsort()


def edge_tree(w):
    """Build a binary bounding hierarchy. An odd last child is carried up."""
    tip = w.origin + w.length[:, None] * w.edge
    order = _spatial_order((w.origin + tip) * .5)
    lo = w.origin.minimum(tip)[order]
    hi = w.origin.maximum(tip)[order]
    levels = [(lo, hi)]
    while len(lo) > 1:
        if len(lo) % 2:
            lo = torch.cat((lo, lo[-1:]))
            hi = torch.cat((hi, hi[-1:]))
        lo = lo[::2].minimum(lo[1::2])
        hi = hi[::2].maximum(hi[1::2])
        levels.append((lo, hi))
    return order, levels


def _overlap(before, after):
    """Clip a segment against all six mirror box faces simultaneously.

    For each face, the least possible signed distance at fraction t is
    (1-t)*before + t*after. All six bounds must be nonpositive at some
    common t. Using each face's most favourable point can only add candidates.
    """
    outside = before > 0
    beyond = after > 0
    fraction = before / (before - after)
    enter = torch.where(outside, fraction, 0.).amax(-1)
    leave = torch.where(beyond, fraction, 1.).amin(-1)
    return ~(outside & beyond).any(-1) & (enter <= leave + 1e-6)


def mirror_pairs(tree, lower, upper, image_min, image_max, batch):
    """Visit intersecting nodes only. Never allocate a wedge × plane table."""
    order, levels = tree
    before = torch.cat((image_min - upper, lower - image_max), dim=1)
    for start in range(0, len(lower), batch):
        plane = torch.arange(start, min(start + batch, len(lower)), device=lower.device)
        stack = [(len(levels) - 1, torch.zeros_like(plane), plane)]
        while stack:
            level, node, plane = stack.pop()
            lo, hi = levels[level]
            after = torch.cat((lo[node] - upper[plane], lower[plane] - hi[node]), dim=1)
            keep = _overlap(before[plane], after)
            node, plane = node[keep], plane[keep]
            if not len(node):
                continue
            if level == 0:
                yield order[node], plane
                continue
            child = torch.cat((2 * node, 2 * node + 1))
            plane = plane.repeat(2)
            if len(levels[level - 1][0]) % 2:
                valid = child < len(levels[level - 1][0])
                child, plane = child[valid], plane[valid]
            for n, p in zip(child.split(batch), plane.split(batch), strict=True):
                stack.append((level - 1, n, p))

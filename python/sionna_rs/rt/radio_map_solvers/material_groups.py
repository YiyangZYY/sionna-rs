"""Share Sionna RT material evaluations across objects and interaction types."""

import torch


def material_groups(materials, objects):
    """Return (material, rows) for each material touched by this ray batch.

    A homogeneous scene needs no host read of the GPU object IDs. Otherwise
    compact the sparse IDs before grouping, so no allocation depends on max ID.
    """
    first = next(iter(materials.values()))
    if all(mat is first for mat in materials.values()):
        return [(first, slice(None))]

    unique, inverse = torch.unique(objects, return_inverse=True)
    groups = {}
    assignment = []
    for oid in unique.tolist():
        mat = materials[oid]
        index, _ = groups.setdefault(id(mat), (len(groups), mat))
        assignment.append(index)
    if len(groups) == 1:
        _, material = next(iter(groups.values()))
        return [(material, slice(None))]
    labels = inverse.new_tensor(assignment)[inverse]
    return [(mat, (labels == i).nonzero().flatten()) for i, mat in groups.values()]

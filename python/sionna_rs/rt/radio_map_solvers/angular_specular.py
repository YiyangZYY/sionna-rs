"""Angle-dependent reflection, scattering and slab transmission on planar maps.

Follows Sionna RT 2.2.1's `sionna/rt/radio_map_solvers/radio_map_solver.py`
and `planar_radio_map.py`. Ray hits and grid membership are discrete. Each
material acts on a four-real-component Jones field in the world basis.
"""

from typing import NamedTuple

import torch
from torch import Tensor

from sionna_rs.rt.antenna_pattern import antenna_pattern_to_world_implicit
from sionna_rs.rt.constants import PI
from sionna_rs.rt.radio_map_solvers.diffuse import hemisphere, scatter
from sionna_rs.rt.radio_map_solvers.material_groups import material_groups
from sionna_rs.rt.radio_map_solvers.precoding import array_weights, element_gain
from sionna_rs.rt.utils.fibonacci import fibonacci_lattice
from sionna_rs.rt.utils.geometry import rotation_matrix


class _Hit(NamedTuple):
    """All surviving rays at one depth with the same interaction history."""

    points: Tensor
    dirs: Tensor
    objects: Tensor
    normals: Tensor
    field: Tensor
    beam: Tensor | None
    solid_angle: float
    depth: int


def _interact(scene, hit, directions, event, polarized, groups):
    """Apply one material response per ray at the actual angle of incidence."""
    outgoing = torch.zeros_like(hit.field)
    for mat, rows in groups:
        if mat is None:
            continue
        incident, normals = hit.dirs[rows], hit.normals[rows]
        if event == "diffuse":
            outgoing[rows] = scatter(mat, hit.field[rows], incident, directions[rows],
                                     normals, hit.solid_angle, scene.frequency)
            continue
        evaluate = mat.eval_refraction if event == "transmission" else mat.eval_reflection
        jones = evaluate(incident, normals, frequency=scene.frequency).to(incident)
        if polarized:
            outgoing[rows] = torch.bmm(jones, hit.field[rows])
        else:
            # Legacy angular model propagates polarization-averaged power.
            outgoing[rows] = jones.square().sum((-2, -1)) * 0.25 * hit.field[rows]
    return outgoing


def _power(field, beam, polarized):
    if not polarized:
        return field
    if beam is None:
        return field.square().sum(1).mean(-1)
    # Combine only at the receiver. A diffuse interaction depends on the
    # incident field for each polarization, even at a null of their sum.
    components = torch.complex(field[:, :2], field[:, 2:])
    return (components * beam[:, None]).sum(-1).abs().square().sum(-1)


def _add_cells(rmap, layer, origins, dirs, next_hit, power, coefficient, polarized):
    """Sum rays crossing the finite measurement plane before the next hit."""
    rotation = rmap.to_world.detach()
    normal = rotation[:, 2]
    cosine = dirs @ normal
    near_parallel = cosine.abs() <= 1e-6
    center = rmap.center.detach()
    distance = ((center - origins) @ normal) / cosine.masked_fill(near_parallel, 1.)
    crosses = ~near_parallel & (distance > 1e-3) & (distance < next_hit)
    points = origins[crosses] + distance[crosses, None] * dirs[crosses]
    local = (points - center) @ rotation[:, :2]
    ny, nx = rmap.cells_per_dim
    ix = (local[:, 0] / rmap.cell_size[0].detach() + nx * .5).floor().long()
    iy = (local[:, 1] / rmap.cell_size[1].detach() + ny * .5).floor().long()
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    indices = iy[inside] * nx + ix[inside]
    incidence = cosine[crosses][inside].abs()
    if not polarized:
        incidence = incidence.clamp_min(1e-2)
    layer.scatter_add_(0, indices, coefficient * power[crosses][inside] / incidence)


def _surface(origins, dirs, distance, ids, normals, rows):
    points = origins[rows] + distance[rows, None] * dirs[rows]
    normals = normals[rows].to(dirs)
    dot = (dirs[rows] * normals).sum(-1, keepdim=True)
    return points, dirs[rows], ids[rows, 0], torch.where(dot > 0., -normals, normals)


def _trace(scene, rmap, layer, tx, array, weights, dirs, max_depth, scale, solid_angle,
           polarized, events, generator):
    origins = tx.position.detach().to(dirs).expand_as(dirs)
    distance, _, ids, normals = scene.trace_closest(origins, dirs, t_min=1e-3)
    rows = ids[:, 0] >= 0
    if not rows.any():
        return
    surface = _surface(origins, dirs, distance, ids, normals, rows)
    rotation = rotation_matrix(tx.orientation.to(dirs))
    departure = surface[1]
    beam = None
    if polarized:
        field = torch.stack([
            antenna_pattern_to_world_implicit(pattern, rotation, departure, "out")
            for pattern in array.antenna_pattern.patterns
        ], dim=-1)
        if weights is not None:
            beam = array_weights(array, (departure @ rotation)[None], weights[None])[0]
    else:
        field = element_gain(array.antenna_pattern, rotation, departure)

    # Enumerate enabled events instead of sampling one and dividing by its
    # probability. Depth-first traversal keeps only the pending siblings.
    pending = [_Hit(*surface, field, beam, solid_angle, 1)]
    while pending:
        hit = pending.pop()
        groups = material_groups(scene._material_per_object, hit.objects)
        for event in events:
            angle = hit.solid_angle
            if event == "diffuse":
                directions = hemisphere(hit.normals, generator)
                angle = 2. * PI
            elif event == "reflection":
                dot = (hit.dirs * hit.normals).sum(-1, keepdim=True)
                directions = hit.dirs - 2. * dot * hit.normals
            else:
                # A thin slab already incorporates the internal bounces.
                directions = hit.dirs
            field = _interact(scene, hit, directions, event, polarized, groups)
            power = _power(field, hit.beam, polarized)
            distance, _, ids, normals = scene.trace_closest(hit.points, directions, t_min=1e-3)
            _add_cells(rmap, layer, hit.points, directions, distance, power, scale * angle, polarized)
            if hit.depth >= max_depth:
                continue
            alive = field.ne(0).any((1, 2)) if polarized else power > 1e-12
            rows = (ids[:, 0] >= 0) & alive
            if rows.any():
                surface = _surface(hit.points, directions, distance, ids, normals, rows)
                beam = hit.beam[rows] if hit.beam is not None else None
                pending.append(_Hit(*surface, field[rows], beam, angle, hit.depth + 1))


def accumulate_angular_specular(
    scene, rmap, layers, tx_list, tx_array, weights, samples_per_tx, max_depth, *, polarized,
    reflection=True, transmission=False, diffuse=False, seed=42,
):
    """Trace a Fibonacci launch lattice, splitting rays at each enabled event."""
    dirs = fibonacci_lattice(samples_per_tx, dtype=scene.dtype, device=scene.device)
    area = float(rmap.cell_size.detach().prod())
    scale = (scene.wavelength / (4. * PI)) ** 2 / area
    solid_angle = 4. * PI / samples_per_tx
    events = [name for name, enabled in (("reflection", reflection), ("transmission", transmission),
                                         ("diffuse", diffuse)) if enabled]
    step = samples_per_tx if weights is None else max(1, (1 << 20) // tx_array.array_size)
    if len(events) > 1 or diffuse:
        step = min(step, 65536)
    for index, tx in enumerate(tx_list):
        # Common random numbers keep results stable under regrouping TXs.
        generator = torch.Generator(device=scene.device).manual_seed(seed) if diffuse else None
        beam = weights[index] if weights is not None else None
        for rays in dirs.split(step):
            _trace(scene, rmap, layers[index], tx, tx_array, beam, rays, max_depth,
                   scale, solid_angle, polarized, events, generator)

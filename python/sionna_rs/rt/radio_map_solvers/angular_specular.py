"""Angle-dependent reflection, scattering and slab transmission on planar maps.

Follows Sionna RT 2.2.1's `sionna/rt/radio_map_solvers/radio_map_solver.py`
and `planar_radio_map.py`. Ray hits and grid membership are discrete. Each
material acts on a four-real-component Jones field in the world basis.
"""

from typing import NamedTuple

import torch
from torch import Tensor

from sionna_rs._ops.rt import radio_map_solvers as _radio_map_ops
from sionna_rs.rt.antenna_pattern import antenna_pattern_to_world_implicit
from sionna_rs.rt.constants import PI
from sionna_rs.rt.radio_map_solvers.diffuse import hemisphere, scatter
from sionna_rs.rt.radio_map_solvers.material_groups import material_groups
from sionna_rs.rt.radio_map_solvers.precoding import array_weights, element_gain, tx_rotations
from sionna_rs.rt.radio_map_solvers.slab_transport import slab_fields, slab_table
from sionna_rs.rt.utils.fibonacci import fibonacci_lattice


class _Hit(NamedTuple):
    """All surviving rays at one depth with the same interaction history."""

    sites: Tensor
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


def _add_cells(rmap, layers, hit, dirs, next_hit, power, coefficient, polarized):
    """Sum rays crossing the finite measurement plane before the next hit."""
    origins = hit.points
    ny, nx = rmap.cells_per_dim
    if (origins.is_cuda and origins.dtype == torch.float32 and not torch.is_grad_enabled()
            and _radio_map_ops.HAS_CUDA_PLANAR_PROJECTION):
        indices, contributions = _radio_map_ops.project_planar_cells(
            origins, dirs, next_hit, power, hit.sites, rmap.center, rmap.to_world, rmap.cell_size,
            num_tx=len(layers), nx=nx, ny=ny, coefficient=coefficient, polarized=polarized,
        )
        layers.view(-1).scatter_add_(0, indices, contributions)
        return

    rotation = rmap.to_world.detach()
    normal = rotation[:, 2]
    cosine = dirs @ normal
    near_parallel = cosine.abs() <= 1e-6
    center = rmap.center.detach()
    distance = ((center - origins) @ normal) / cosine.masked_fill(near_parallel, 1.)
    crosses = ~near_parallel & (distance > 1e-3) & (distance < next_hit)
    points = origins + distance[:, None] * dirs
    local = (points - center) @ rotation[:, :2]
    ix = (local[:, 0] / rmap.cell_size[0].detach() + nx * .5).floor().long()
    iy = (local[:, 1] / rmap.cell_size[1].detach() + ny * .5).floor().long()
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    rows = (crosses & inside).nonzero().flatten()
    indices = (hit.sites[rows] * ny + iy[rows]) * nx + ix[rows]
    incidence = cosine[rows].abs()
    if not polarized:
        incidence = incidence.clamp_min(1e-2)
    layers.view(-1).scatter_add_(0, indices, coefficient * power[rows] / incidence)


def _surface(origins, dirs, distance, ids, normals, rows):
    points = origins[rows] + distance[rows, None] * dirs[rows]
    normals = normals[rows].to(dirs)
    dot = (dirs[rows] * normals).sum(-1, keepdim=True)
    return points, dirs[rows], ids[rows, 0], torch.where(dot > 0., -normals, normals)


def _trace(scene, rmap, layers, positions, rotations, array, weights, rays, max_depth, scale,
           solid_angle, polarized, events, generators, slabs):
    # Launch in TX-major order. Carry the site along with each surviving ray.
    origins = positions[:, None].expand(-1, len(rays), -1).reshape(-1, 3)
    dirs = rays.expand(len(positions), -1, -1).reshape(-1, 3)
    distance, _, ids, normals = scene.trace_closest(origins, dirs, t_min=1e-3)
    rows = (ids[:, 0] >= 0).nonzero().flatten()
    if not len(rows):
        return
    sites = rows // len(rays)
    surface = _surface(origins, dirs, distance, ids, normals, rows)
    rotation = rotations[sites]
    departure = surface[1]
    beam = None
    if polarized:
        field = torch.stack([
            antenna_pattern_to_world_implicit(pattern, rotation, departure, "out")
            for pattern in array.antenna_pattern.patterns
        ], dim=-1)
        if weights is not None:
            local = torch.matmul(rays, rotations)
            beam = array_weights(array, local, weights).flatten(0, 1)[rows]
    else:
        field = element_gain(array.antenna_pattern, rotation, departure)

    # Enumerate enabled events instead of sampling one and dividing by its
    # probability. Depth-first traversal keeps only the pending siblings.
    pending = [_Hit(sites, *surface, field, beam, solid_angle, 1)]
    while pending:
        hit = pending.pop()
        scattered = hemisphere(hit.normals, generators, hit.sites) if generators else None
        if slabs is None:
            groups = material_groups(scene._material_per_object, hit.objects)
        else:
            fields = slab_fields(slabs, hit, events, scattered)
        for event in events:
            angle = hit.solid_angle
            if event == "diffuse":
                directions = scattered
                angle = 2. * PI
            elif event == "reflection":
                dot = (hit.dirs * hit.normals).sum(-1, keepdim=True)
                directions = hit.dirs - 2. * dot * hit.normals
            else:
                # A thin slab already incorporates the internal bounces.
                directions = hit.dirs
            if slabs is None:
                field = _interact(scene, hit, directions, event, polarized, groups)
            else:
                field = fields[event]
            power = _power(field, hit.beam, polarized)
            distance, _, ids, normals = scene.trace_closest(hit.points, directions, t_min=1e-3)
            _add_cells(rmap, layers, hit, directions, distance, power, scale * angle, polarized)
            if hit.depth >= max_depth:
                continue
            alive = field.ne(0).any((1, 2)) if polarized else power > 1e-12
            rows = ((ids[:, 0] >= 0) & alive).nonzero().flatten()
            if len(rows):
                surface = _surface(hit.points, directions, distance, ids, normals, rows)
                beam = hit.beam[rows] if hit.beam is not None else None
                pending.append(_Hit(hit.sites[rows], *surface, field[rows], beam, angle, hit.depth + 1))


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
    # Keep the original per-TX chunk boundaries for diffuse RNG replay. Limit
    # both the launch lattice and the temporary steering matrix for wide arrays.
    budget = min(65536, max(1, (1 << 20) // tx_array.array_size)) if weights is not None else 65536
    batch = max(1, budget // samples_per_tx)
    slabs = slab_table(scene) if transmission and len(events) > 1 else None
    for start in range(0, len(tx_list), batch):
        txs = tx_list[start:start + batch]
        positions = torch.stack([tx.position.detach().to(dirs) for tx in txs])
        rotations = tx_rotations(txs, dirs)
        generators = [torch.Generator(device=scene.device).manual_seed(seed) for _ in txs] if diffuse else None
        beams = weights[start:start + batch] if weights is not None else None
        for rays in dirs.split(budget):
            _trace(scene, rmap, layers[start:start + batch], positions, rotations, tx_array,
                   beams, rays, max_depth, scale, solid_angle, polarized, events, generators, slabs)

"""Angle-dependent specular reflection or slab transmission on planar maps.

Follows Sionna RT 2.2.1's `sionna/rt/radio_map_solvers/radio_map_solver.py`
and `planar_radio_map.py`. Ray hits and grid membership are discrete. Each
material acts on a four-real-component Jones field in the world basis.
"""

import torch
from torch import Tensor

from sionna_rs.rt.antenna_pattern import antenna_pattern_to_world_implicit
from sionna_rs.rt.constants import PI
from sionna_rs.rt.radio_map_solvers.precoding import array_weights, element_gain
from sionna_rs.rt.utils.fibonacci import fibonacci_lattice
from sionna_rs.rt.utils.geometry import rotation_matrix


def _launch(tx_array, rotation: Tensor, dirs: Tensor, weights: Tensor | None) -> Tensor:
    """Launch [rays, 4, patterns] independent fields, or one coherent field."""
    patterns = tx_array.antenna_pattern.patterns
    fields = torch.stack([
        antenna_pattern_to_world_implicit(pattern, rotation, dirs, "out")
        for pattern in patterns
    ], dim=-1)
    if weights is None:
        return fields

    # Specular Jones matrices are complex-linear. Applying the complex beam
    # coefficients once at launch is equivalent to combining at each cell.
    beam = array_weights(tx_array, (dirs @ rotation)[None], weights[None])[0]
    complex_fields = torch.complex(fields[:, :2], fields[:, 2:])
    combined = (complex_fields * beam[:, None]).sum(-1, keepdim=True)
    return torch.cat((combined.real, combined.imag), dim=1)


def _interact(scene, objects, dirs, normals, incoming, polarized, transmission):
    """Apply a per-ray material response at the actual angle of incidence."""
    outgoing = torch.zeros_like(incoming)
    for oid in objects.unique().tolist():
        mat = scene._material_per_object[oid]
        if mat is None:
            continue
        hit = objects == oid
        evaluate = mat.eval_refraction if transmission else mat.eval_reflection
        jones = evaluate(dirs[hit], normals[hit], frequency=scene.frequency).to(dirs)
        if polarized:
            outgoing[hit] = torch.bmm(jones, incoming[hit])
        else:
            # Legacy angular model propagates polarization-averaged power.
            outgoing[hit] = jones.square().sum((-2, -1)) * 0.25 * incoming[hit]
    return outgoing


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


def _trace(scene, rmap, layer, tx, tx_array, weights, dirs, max_depth, coefficient,
           polarized, transmission):
    rotation = rotation_matrix(tx.orientation.to(dirs))
    origins = tx.position.detach().to(dirs).expand_as(dirs)
    distance, _, ids, normals = scene.trace_closest(origins, dirs, t_min=1e-3)
    for depth in range(max_depth):
        hit = ids[:, 0] >= 0
        if not hit.any():
            break
        dirs = dirs[hit]
        points = origins[hit] + distance[hit, None] * dirs
        normals = normals[hit].to(dirs)
        dot = (dirs * normals).sum(-1, keepdim=True)
        oriented = torch.where(dot > 0., -normals, normals)
        # Sionna's thin slab includes internal bounces in its transmission
        # matrix. The emerging ray continues in the incident direction.
        next_dirs = dirs if transmission else dirs - 2. * dot * normals

        if depth == 0:
            if polarized:
                incoming = _launch(tx_array, rotation, dirs, weights)
            else:
                incoming = element_gain(tx_array.antenna_pattern, rotation, dirs)
        else:
            incoming = outgoing[hit]
        outgoing = _interact(scene, ids[hit, 0], dirs, oriented, incoming, polarized, transmission)
        # Element-only mode averages the independent polarizations.
        power = outgoing.square().sum(1).mean(-1) if polarized else outgoing
        # Reuse the closest-hit query for both occlusion and the next bounce.
        distance, _, ids, normals = scene.trace_closest(points, next_dirs, t_min=1e-3)
        _add_cells(rmap, layer, points, next_dirs, distance, power, coefficient, polarized)

        alive = power > (0. if polarized else 1e-12)
        origins, dirs, outgoing = points[alive], next_dirs[alive], outgoing[alive]
        distance, ids, normals = distance[alive], ids[alive], normals[alive]


def accumulate_angular_specular(
    scene, rmap, layers, tx_list, tx_array, weights, samples_per_tx, max_depth, *, polarized,
    transmission=False,
):
    """Trace each TX independently using the Sionna Fibonacci lattice."""
    dirs = fibonacci_lattice(samples_per_tx, dtype=scene.dtype, device=scene.device)
    area = float(rmap.cell_size.detach().prod())
    coefficient = scene.wavelength ** 2 / (4. * PI * samples_per_tx * area)
    # Bound temporary steering tensors for large panels at inference time.
    step = samples_per_tx if weights is None else max(1, (1 << 20) // tx_array.array_size)
    for index, tx in enumerate(tx_list):
        beam = weights[index] if weights is not None else None
        for rays in dirs.split(step):
            _trace(scene, rmap, layers[index], tx, tx_array, beam, rays, max_depth,
                   coefficient, polarized, transmission)

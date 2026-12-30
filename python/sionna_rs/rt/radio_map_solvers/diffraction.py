"""Cell-center UTD power using Sionna RT 2.2.1's path_solvers/field_calculator.py."""

import torch

from ..antenna_pattern import antenna_pattern_to_world_implicit
from ..constants import PI
from ..radio_materials.diffraction import diffraction_matrix
from ..utils.geometry import rotation_matrix
from ..utils.reflected_wedges import ReflectedDiffractionPaths, reflected_diffraction_paths
from ..utils.wedges import diffraction_paths
from .angular_specular import _power
from .material_groups import material_groups
from .precoding import array_weights


def _mirror_matrix(scene, paths, direction):
    """World-basis Jones response for each finite mirror hit."""
    response = direction.new_zeros((len(direction), 4, 4))
    for material, rows in material_groups(scene._material_per_object, paths.reflection_object_id):
        if material is not None:
            response[rows] = material.eval_reflection(
                direction[rows], paths.reflection_normal[rows], frequency=scene.frequency,
            ).to(direction)
    return response


def _ray_power(scene, paths, array, tx, targets, weights):
    """Propagate fields in path order, using the full ranges on both sides of the edge."""
    source = tx.position.to(targets)
    destination = targets[paths.target]
    incoming = paths.point - source
    outgoing = destination - paths.point
    reflected = isinstance(paths, ReflectedDiffractionPaths)
    if reflected:
        first = paths.reflection_first[:, None]
        mirror = paths.reflection_point
        departure = torch.where(first, mirror - source, incoming)
        incoming = torch.where(first, paths.point - mirror, incoming)
        outgoing = torch.where(first, outgoing, mirror - paths.point)
    s_prime = incoming.norm(dim=-1)
    s = outgoing.norm(dim=-1)
    k_i = incoming / s_prime[:, None]
    k_o = outgoing / s[:, None]
    if reflected:
        # The mirror is adjacent to either the TX or the measurement point.
        extra = torch.where(first, departure, destination - mirror).norm(dim=-1)
        s_prime = s_prime + torch.where(paths.reflection_first, extra, 0.)
        s = s + torch.where(paths.reflection_first, 0., extra)
        k_tx = torch.nn.functional.normalize(departure, dim=-1)
        reflection = _mirror_matrix(scene, paths, torch.where(first, k_tx, k_o))
    else:
        k_tx = k_i

    rotation = rotation_matrix(tx.orientation.to(targets))
    field = torch.stack([
        antenna_pattern_to_world_implicit(pattern, rotation, k_tx, "out")
        for pattern in array.antenna_pattern.patterns
    ], dim=-1)
    beam = None
    if weights is not None:
        beam = array_weights(array, (k_tx @ rotation)[None], weights)[0]
    if reflected:
        field = torch.where(first[..., None], reflection @ field, field)
    diffracted = torch.zeros_like(field)
    for material, rows in material_groups(scene._material_per_object, paths.object_id):
        jones = diffraction_matrix(
            material, k_i[rows], k_o[rows], paths.n0[rows], paths.nn[rows], paths.edge[rows],
            s_prime[rows], s[rows], scene.frequency,
        )
        diffracted[rows] = torch.bmm(jones, field[rows])
    if reflected:
        diffracted = torch.where(first[..., None], diffracted, reflection @ diffracted)
    scale = (scene.wavelength / (4. * PI)) ** 2
    return _power(diffracted, beam, True) * scale / (s_prime * s * (s_prime + s))


def diffraction_gain(scene, geometry, array, sites, targets, weights, planes=None):
    """Sum powers of separate visible paths, including optional mirror interactions."""
    gain = targets.new_zeros((len(sites), len(targets)))
    finders = [(diffraction_paths, {})]
    if planes is not None:
        finders.append((reflected_diffraction_paths, {"planes": planes}))
    for t, tx in enumerate(sites):
        beam = weights[t:t + 1] if weights is not None else None
        for finder, options in finders:
            paths = finder(scene, tx.position, targets, geometry=geometry, **options)
            if len(paths.target):
                power = _ray_power(scene, paths, array, tx, targets, beam)
                gain[t].scatter_add_(0, paths.target, power)
    return gain

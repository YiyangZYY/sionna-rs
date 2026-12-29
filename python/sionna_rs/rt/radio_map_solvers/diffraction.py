"""Cell-center UTD power using Sionna RT 2.2.1's path_solvers/field_calculator.py."""

import torch

from ..antenna_pattern import antenna_pattern_to_world_implicit
from ..constants import PI
from ..radio_materials.diffraction import diffraction_matrix
from ..utils.geometry import rotation_matrix
from ..utils.wedges import diffraction_paths
from .angular_specular import _power
from .material_groups import material_groups
from .precoding import array_weights


def diffraction_gain(scene, geometry, array, sites, targets, weights):
    """Sum the power of independent visible edges, including TX beamforming."""
    gain = targets.new_zeros((len(sites), len(targets)))
    scale = (scene.wavelength / (4. * PI)) ** 2
    for t, tx in enumerate(sites):
        paths = diffraction_paths(scene, tx.position, targets, geometry=geometry)
        if not len(paths.target):
            continue
        source = paths.point - tx.position.to(targets)
        destination = targets[paths.target] - paths.point
        s_prime = source.norm(dim=-1)
        s = destination.norm(dim=-1)
        k_i = source / s_prime[:, None]
        k_o = destination / s[:, None]
        rotation = rotation_matrix(tx.orientation.to(targets))
        field = torch.stack([
            antenna_pattern_to_world_implicit(pattern, rotation, k_i, "out")
            for pattern in array.antenna_pattern.patterns
        ], dim=-1)
        beam = None
        if weights is not None:
            beam = array_weights(array, (k_i @ rotation)[None], weights[t:t + 1])[0]
        outgoing = torch.zeros_like(field)
        for material, rows in material_groups(scene._material_per_object, paths.object_id):
            jones = diffraction_matrix(
                material, k_i[rows], k_o[rows], paths.n0[rows],
                paths.nn[rows], paths.edge[rows], s_prime[rows], s[rows], scene.frequency,
            )
            outgoing[rows] = torch.bmm(jones, field[rows])
        power = _power(outgoing, beam, True) * scale / (s_prime * s * (s_prime + s))
        gain[t].scatter_add_(0, paths.target, power)
    return gain

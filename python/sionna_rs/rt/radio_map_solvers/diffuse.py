"""Diffuse fields following Sionna RT 2.2.1 radio_material.py and radio_map_solver.py."""

import torch

from ..constants import PI
from ..radio_materials.radio_material import _frame_from_normal


def hemisphere(normals, generator):
    """Uniform directions in the incident half-space, shared by both polarizations."""
    u, v = torch.rand((2, len(normals)), generator=generator, device=normals.device,
                      dtype=normals.dtype)
    radius = (1. - u.square()).sqrt()
    phi = 2. * PI * v
    local = torch.stack((radius * phi.cos(), radius * phi.sin(), u), dim=-1)
    return torch.bmm(_frame_from_normal(normals), local.unsqueeze(-1)).squeeze(-1)


def scatter(material, incoming, incident, outgoing, normal, solid_angle, frequency):
    """The diffuse Jones response depends on the incident polarization's field."""
    # Share the geometry and slab calculation over polarizations. The
    # field-dependent scattering gain still has a separate value per port.
    fields = incoming.transpose(1, 2)
    matrix = material.eval_diffuse(
        incident[:, None], outgoing[:, None], normal[:, None], fields, solid_angle,
        frequency=frequency,
    ).to(fields)
    return (matrix @ fields.unsqueeze(-1)).squeeze(-1).transpose(1, 2)

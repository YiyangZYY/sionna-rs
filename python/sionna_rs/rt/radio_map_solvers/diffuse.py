"""Diffuse fields following Sionna RT 2.2.1 radio_material.py and radio_map_solver.py."""

import torch

from ..constants import PI
from ..radio_materials.radio_material import _frame_from_normal


def hemisphere(normals, generators, sites):
    """Draw each TX's original [2, hits] stream, then rotate the batch together."""
    if len(generators) == 1:
        counts = [len(normals)]
    else:
        # Stable compaction leaves rays in TX order, including after bounces.
        # One histogram covers all sites, even those with no surviving rays.
        counts = sites.new_zeros(len(generators)).scatter_add_(
            0, sites, torch.ones_like(sites),
        ).tolist()
    draws = [
        torch.rand((2, count), generator=g, device=normals.device, dtype=normals.dtype)
        for count, g in zip(counts, generators, strict=True) if count
    ]
    u, v = draws[0] if len(draws) == 1 else torch.cat(draws, dim=1)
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

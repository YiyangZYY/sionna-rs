"""Batched inference for Sionna RT 2.2.1's radio_materials/radio_material.py.

A slab hit has one incidence frame and one Fresnel solve. Reflection and
Lambertian scattering share the unreduced reflected field. The material
methods remain the reference for autograd and custom scattering patterns.
"""

from typing import NamedTuple

import torch
from torch import Tensor

from sionna_rs._ops.rt import lambertian

from ..constants import PI, SPEED_OF_LIGHT
from ..radio_materials.itu_material import ITURadioMaterial
from ..radio_materials.radio_material import (
    RadioMaterial,
    _frame_from_normal,
    implicit_basis_vector,
    itu_coefficients_single_layer_slab,
    jones_matrix_from_real_imag,
    jones_matrix_rotator,
    jones_matrix_to_world_implicit,
    theta_hat,
    theta_phi_from_unit_vec,
)
from ..radio_materials.scattering_pattern import LambertianPattern


class Slabs(NamedTuple):
    objects: Tensor
    material: Tensor
    eta: Tensor
    thickness: Tensor
    scattering: Tensor
    xpd: Tensor
    wavelength: Tensor


def slab_table(scene):
    """Pack scalars once per distinct standard material, preserving sparse object IDs."""
    if torch.is_grad_enabled():
        return None
    objects = sorted(scene._material_per_object)
    unique = {}
    rows = []
    for oid in objects:
        mat = scene._material_per_object[oid]
        if type(mat) not in (RadioMaterial, ITURadioMaterial) or mat.dtype != scene.dtype:
            return None
        if type(mat.scattering_pattern) is not LambertianPattern:
            return None
        if type(mat) is RadioMaterial and mat.frequency_update_callback is not None:
            return None
        index, _ = unique.setdefault(id(mat), (len(unique), mat))
        rows.append(index)
    materials = [mat for _, mat in unique.values()]

    def collect(values):
        return torch.stack([v.to(scene.device) for v in values])

    frequency = torch.as_tensor(scene.frequency, device=scene.device, dtype=scene.dtype)
    return Slabs(
        torch.tensor(objects, device=scene.device), torch.tensor(rows, device=scene.device),
        collect(m.complex_relative_permittivity(scene.frequency) for m in materials),
        collect(m.thickness for m in materials), collect(m.scattering_coefficient for m in materials),
        collect(m._xpd_matrix() for m in materials), SPEED_OF_LIGHT / frequency,
    )


def _diffuse(hit, outgoing, reflected, scattering, xpd):
    """Apply the incident-field magnitude ratio separately to each polarization."""
    incident = hit.field.norm(dim=1)
    ratio = reflected.norm(dim=1) / incident.masked_fill(incident == 0., 1.)
    pattern = (hit.normals * outgoing).sum(-1).abs() / PI
    scale = scattering * (pattern * hit.solid_angle).sqrt()
    k_i = hit.dirs
    to_theta = jones_matrix_rotator(
        k_i, implicit_basis_vector(k_i), theta_hat(*theta_phi_from_unit_vec(k_i)),
    )
    to_world = jones_matrix_rotator(
        outgoing, theta_hat(*theta_phi_from_unit_vec(outgoing)), implicit_basis_vector(outgoing),
    )
    rotation = to_world @ xpd @ to_theta
    matrix = jones_matrix_from_real_imag(rotation, torch.zeros_like(rotation))
    return (matrix @ hit.field) * (scale[:, None] * ratio)[:, None, :]


def slab_fields(table, hit, events, outgoing):
    """Evaluate all enabled branches for all slabs hit in this traversal."""
    if len(table.eta) == 1:
        rows = 0
    else:
        rows = table.material[torch.searchsorted(table.objects, hit.objects.contiguous())]
    frame = _frame_from_normal(hit.normals)
    local = torch.einsum("...ji,...j->...i", frame, hit.dirs)
    re, rm, te, tm = itu_coefficients_single_layer_slab(
        -local[:, 2], table.eta[rows], table.thickness[rows], table.wavelength,
    )
    reflected_dir = torch.cat((local[:, :2], -local[:, 2:]), dim=1)
    reflected, transmitted = jones_matrix_to_world_implicit(
        torch.stack((re, te)), torch.stack((rm, tm)), frame[None], local[None],
        torch.stack((reflected_dir, local)),
    )
    scattering = table.scattering[rows]
    reflected = reflected @ hit.field
    fields = {"transmission": transmitted @ hit.field}
    if "reflection" in events:
        reduction = (1. - scattering.square()).clamp_min(0.).sqrt()
        fields["reflection"] = reflected * reduction[..., None, None]
    if "diffuse" in events:
        xpd = table.xpd[rows]
        if (hit.field.is_cuda and hit.field.dtype == torch.float32 and hit.field.shape[-1] in (1, 2)
                and lambertian.HAS_CUDA_LAMBERTIAN):
            n = len(hit.field)
            fields["diffuse"] = lambertian.lambertian_field(
                hit.dirs, outgoing, hit.normals, hit.field, reflected,
                scattering.expand(n), xpd.expand(n, 2, 2), solid_angle=hit.solid_angle,
            )
        else:
            fields["diffuse"] = _diffuse(hit, outgoing, reflected, scattering, xpd)
    return fields

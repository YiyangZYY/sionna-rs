#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Uniform theory of diffraction (UTD) for a wedge with two slab faces.

Follows Sionna RT 2.2.1's RadioMaterial._diffraction_matrix in
`sionna/rt/radio_materials/radio_material.py`. All basis changes are evaluated
in world coordinates, so only the transverse two-component fields rotate.
"""


import torch
from torch import Tensor

from ..constants import PI, SPEED_OF_LIGHT
from ..utils.electromagnetics import cot_times_f_utd, itu_coefficients_single_layer_slab
from ..utils.geometry import cross, dot, normalize
from ..utils.jones import (
    implicit_basis_vector,
    jones_matrix_from_real_imag,
    jones_matrix_rotator,
    transverse_basis_from_normal,
)
from ..utils.misc import safe_atan2
from .absorber_material import AbsorberMaterial


def _coefficients(phi, phi_prime, exterior, sin_beta, k, s_prime, s):
    """Four UTD terms with finite limits at the shadow and reflection boundaries."""
    n = exterior / PI
    kl = k * (s_prime * s / (s_prime + s)) * sin_beta.square()
    factor = -(1 - 1j) / (2 * n * (4 * PI * k).sqrt() * sin_beta)

    # Evaluate both signs of each angle in one pass through the Fresnel integral.
    delta, total = phi - phi_prime, phi + phi_prime
    beta = torch.stack((delta, -delta, total, -total))
    m = ((PI + beta) / (2 * exterior)).round()
    a = 2 * (exterior * m - beta / 2).cos().square()
    psi = (PI + beta) / (2 * n)
    return (factor * cot_times_f_utd(psi, kl * a, n, kl)).unbind(0)


def _face_matrix(k_i, edge, normal, phi_in, eta, thickness, wavelength, reduction):
    """Face reflection expressed in the two shadow-boundary polarization bases."""
    cosine = dot(k_i, normal)
    reflected = normalize(k_i - 2 * cosine[:, None] * normal)
    phi_out = -normalize(cross(reflected, edge))
    transverse = transverse_basis_from_normal(k_i, normal)
    w_in = jones_matrix_rotator(k_i, phi_in, transverse)
    w_out = jones_matrix_rotator(reflected, transverse, phi_out)
    te, tm, _, _ = itu_coefficients_single_layer_slab(cosine.abs(), eta, thickness, wavelength)
    diagonal = torch.stack((te, tm), dim=-1) * reduction
    return (w_out * diagonal[:, None, :]) @ w_in.to(diagonal.dtype)


def diffraction_matrix(material, k_i: Tensor, k_o: Tensor, n0: Tensor, nn: Tensor,
                       edge: Tensor, s_prime: Tensor, s: Tensor, frequency) -> Tensor:
    """Return [N, 4, 4] real Jones matrices in the world implicit basis.

    All [N, 3] vectors are unit vectors. k_i travels toward the wedge and
    k_o away from it. The caller orders the faces and orients the edge for
    incidence on face 0. s_prime and s are the [N] source and target ranges
    in metres. The caller applies the spreading factor 1/sqrt(s's(s'+s)).
    """
    if material is None or isinstance(material, AbsorberMaterial):
        return k_i.new_zeros((len(k_i), 4, 4))

    n0 = torch.where(dot(k_i, n0)[:, None] > 0, -n0, n0)
    exterior = 2 * PI - torch.acos((-dot(n0, nn)).clamp(-1., 1.))
    tangent = normalize(cross(n0, edge))
    # Azimuth in the plane perpendicular to the edge, measured from face 0.
    phi_prime = safe_atan2(-dot(k_i, n0), -dot(k_i, tangent)) % (2 * PI)
    phi = safe_atan2(dot(k_o, n0), dot(k_o, tangent)) % (2 * PI)
    sin_beta = torch.linalg.vector_norm(cross(k_i, edge), dim=-1)
    # Edge-parallel rays have no diffraction plane. Keep them out of the pole.
    valid = (sin_beta > torch.finfo(k_i.dtype).eps) & (s > 0) & (s_prime > 0)
    sin_beta = torch.where(valid, sin_beta, 1.)
    wavelength = SPEED_OF_LIGHT / torch.as_tensor(frequency, device=k_i.device, dtype=k_i.dtype)
    d1, d2, d3, d4 = _coefficients(
        phi, phi_prime, exterior, sin_beta, 2 * PI / wavelength,
        torch.where(valid, s_prime, 1.), torch.where(valid, s, 1.),
    )

    phi_in = normalize(cross(k_i, edge))
    phi_out = -normalize(cross(k_o, edge))
    eta = material.complex_relative_permittivity(frequency).to(d1)
    reduction = (1 - material.scattering_coefficient.to(k_i).square()).clamp_min(0.).sqrt()
    slab = eta, material.thickness.to(k_i), wavelength, reduction
    r0 = _face_matrix(k_i, edge, n0, phi_in, *slab)
    rn = _face_matrix(k_i, edge, nn, phi_in, *slab)
    # In the wide exterior sector the n-face term uses a perfect reflector.
    wide = exterior > PI + phi_prime
    rn = torch.where(wide[:, None, None], -torch.eye(2, device=k_i.device, dtype=rn.dtype), rn)
    response = r0 * (d1 - d4)[:, None, None] + rn * (d2 - d3)[:, None, None]

    w_in = jones_matrix_rotator(k_i, implicit_basis_vector(k_i), phi_in)
    w_out = jones_matrix_rotator(k_o, phi_out, implicit_basis_vector(k_o))
    matrix = jones_matrix_from_real_imag(
        w_out @ response.real @ w_in, w_out @ response.imag @ w_in,
    )
    return torch.where(valid[:, None, None], matrix, 0.)

#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Utilities for Jones calculus.

Ported from ``sionna/rt/utils/jones.py`` (Sionna RT 2.2.1).
"""

from __future__ import annotations

import torch

from .geometry import cross, dot, normalize, theta_hat, theta_phi_from_unit_vec
from .misc import _as_float_tensor


def implicit_basis_vector(k: torch.Tensor) -> torch.Tensor:
    r"""Returns the reference basis vector for a Jones vector propagating along ``k``.

    Uses :math:`\hat{\boldsymbol{\theta}}(\theta, \varphi)` away from the poles,
    with a deterministic fallback orthogonal to ``k`` near the poles.
    """
    k = _as_float_tensor(k)
    theta, phi = theta_phi_from_unit_vec(k)
    v = theta_hat(theta, phi)

    near_pole = torch.abs(k[..., 2]) > (1.0 - 5e-7)
    fallback_ref = torch.zeros_like(k)
    fallback_ref[..., 0] = -1.0
    fallback = fallback_ref - dot(fallback_ref, k, keepdim=True) * k
    fallback = normalize(fallback)

    return torch.where(near_pole.unsqueeze(-1), fallback, v)


def transverse_basis_from_normal(
    k: torch.Tensor,
    normal: torch.Tensor,
) -> torch.Tensor:
    r"""Returns a deterministic transverse electric basis vector :math:`\hat{\mathbf{k}}\times\hat{\mathbf{n}}`."""
    k = _as_float_tensor(k)
    normal = _as_float_tensor(normal, dtype=k.dtype, device=k.device)
    basis = cross(k, normal)
    sq_norm = dot(basis, basis)
    degenerate = sq_norm < 1e-12

    ref_x = torch.zeros_like(k)
    ref_x[..., 0] = 1.0
    ref_y = torch.zeros_like(k)
    ref_y[..., 1] = 1.0
    reference = torch.where(
        (torch.abs(k[..., 0]) < 0.9).unsqueeze(-1),
        ref_x,
        ref_y,
    )
    fallback = reference - dot(reference, k, keepdim=True) * k
    basis = torch.where(degenerate.unsqueeze(-1), fallback, basis)
    return normalize(basis)


def jones_matrix_rotator(
    k: torch.Tensor,
    s_current: torch.Tensor,
    s_target: torch.Tensor,
) -> torch.Tensor:
    """2x2 change-of-basis matrix rotating a Jones vector from ``s_current`` to ``s_target``."""
    k = _as_float_tensor(k)
    s_current = _as_float_tensor(s_current, dtype=k.dtype, device=k.device)
    s_target = _as_float_tensor(s_target, dtype=k.dtype, device=k.device)
    c = dot(s_current, s_target)
    s = dot(k, cross(s_current, s_target))
    row1 = torch.stack([c, s], dim=-1)
    row2 = torch.stack([-s, c], dim=-1)
    return torch.stack([row1, row2], dim=-2)


def rotation_between_bases(
    k: torch.Tensor,
    s_current: torch.Tensor,
    s_target: torch.Tensor,
) -> torch.Tensor:
    """Alias for :func:`jones_matrix_rotator`."""
    return jones_matrix_rotator(k, s_current, s_target)


def jones_matrix_rotator_flip_forward(k: torch.Tensor) -> torch.Tensor:
    """2x2 change-of-basis matrix flipping propagation direction from ``k`` to ``-k``."""
    k = _as_float_tensor(k)
    s_current = implicit_basis_vector(k)
    s_target = implicit_basis_vector(-k)
    a = dot(s_current, s_target)
    zeros = torch.zeros_like(a)
    row1 = torch.stack([a, zeros], dim=-1)
    row2 = torch.stack([zeros, -a], dim=-1)
    return torch.stack([row1, row2], dim=-2)


def to_world_jones_rotator(
    to_world: torch.Tensor,
    k_local: torch.Tensor,
) -> torch.Tensor:
    """2x2 change-of-basis matrix from local implicit frame to world implicit frame."""
    to_world = _as_float_tensor(to_world)
    k_local = _as_float_tensor(k_local, dtype=to_world.dtype, device=to_world.device)
    k_world = torch.matmul(to_world, k_local.unsqueeze(-1)).squeeze(-1)
    s_current = implicit_basis_vector(k_local)
    s_current = torch.matmul(to_world, s_current.unsqueeze(-1)).squeeze(-1)
    s_target = implicit_basis_vector(k_world)
    return jones_matrix_rotator(k_world, s_current, s_target)


def jones_to_world(
    jones_local: torch.Tensor,
    to_world: torch.Tensor,
    k_local: torch.Tensor,
) -> torch.Tensor:
    """Transform a 2-element complex (or 4-element real) Jones vector from local to world implicit frame."""
    rot = to_world_jones_rotator(to_world, k_local)
    if jones_local.is_complex():
        rot_c = rot.to(dtype=jones_local.dtype)
        return torch.matmul(rot_c, jones_local.unsqueeze(-1)).squeeze(-1)
    if jones_local.shape[-1] == 4:
        re = torch.matmul(rot, jones_local[..., :2].unsqueeze(-1)).squeeze(-1)
        im = torch.matmul(rot, jones_local[..., 2:].unsqueeze(-1)).squeeze(-1)
        return torch.cat([re, im], dim=-1)
    return torch.matmul(rot, jones_local.unsqueeze(-1)).squeeze(-1)


def world_to_jones(
    jones_world: torch.Tensor,
    to_world: torch.Tensor,
    k_local: torch.Tensor,
) -> torch.Tensor:
    """Transform a 2-element complex (or 4-element real) Jones vector from world to local implicit frame."""
    rot_t = to_world_jones_rotator(to_world, k_local).transpose(-1, -2)
    if jones_world.is_complex():
        rot_c = rot_t.to(dtype=jones_world.dtype)
        return torch.matmul(rot_c, jones_world.unsqueeze(-1)).squeeze(-1)
    if jones_world.shape[-1] == 4:
        re = torch.matmul(rot_t, jones_world[..., :2].unsqueeze(-1)).squeeze(-1)
        im = torch.matmul(rot_t, jones_world[..., 2:].unsqueeze(-1)).squeeze(-1)
        return torch.cat([re, im], dim=-1)
    return torch.matmul(rot_t, jones_world.unsqueeze(-1)).squeeze(-1)


def jones_matrix_from_real_imag(
    real: torch.Tensor,
    imag: torch.Tensor,
) -> torch.Tensor:
    r"""Builds the 4x4 real block matrix equivalent to a 2x2 complex Jones matrix.

    .. math::
        \mathbf{M} = \begin{bmatrix} \Re\{\mathbf{J}\} & -\Im\{\mathbf{J}\} \\
                                     \Im\{\mathbf{J}\} &  \Re\{\mathbf{J}\} \end{bmatrix}
    """
    top = torch.cat([real, -imag], dim=-1)
    bottom = torch.cat([imag, real], dim=-1)
    return torch.cat([top, bottom], dim=-2)


def jones_matrix_to_world_implicit(
    c1: torch.Tensor,
    c2: torch.Tensor,
    to_world: torch.Tensor,
    k_in_local: torch.Tensor,
    k_out_local: torch.Tensor,
) -> torch.Tensor:
    """Builds the 4x4 real Jones matrix in the world implicit frame for reflection/refraction."""
    to_world = _as_float_tensor(to_world)
    k_in_local = _as_float_tensor(k_in_local, dtype=to_world.dtype, device=to_world.device)
    k_out_local = _as_float_tensor(k_out_local, dtype=to_world.dtype, device=to_world.device)

    z_axis = torch.zeros_like(k_in_local)
    z_axis[..., 2] = 1.0
    si_target_local = transverse_basis_from_normal(k_in_local, z_axis)
    so_current_local = si_target_local

    k_in_world = torch.matmul(to_world, k_in_local.unsqueeze(-1)).squeeze(-1)
    k_out_world = torch.matmul(to_world, k_out_local.unsqueeze(-1)).squeeze(-1)

    to_local = to_world.transpose(-1, -2)
    si_current_world = implicit_basis_vector(k_in_world)
    si_current_local = torch.matmul(to_local, si_current_world.unsqueeze(-1)).squeeze(-1)
    in_rotator = jones_matrix_rotator(k_in_local, si_current_local, si_target_local)

    so_current_world = torch.matmul(to_world, so_current_local.unsqueeze(-1)).squeeze(-1)
    so_target_world = implicit_basis_vector(k_out_world)
    out_rotator = jones_matrix_rotator(k_out_world, so_current_world, so_target_world)

    c1_t = torch.as_tensor(c1, device=to_world.device)
    c2_t = torch.as_tensor(c2, device=to_world.device)
    c1_real = c1_t.real.to(dtype=to_world.dtype)
    c1_imag = c1_t.imag.to(dtype=to_world.dtype)
    c2_real = c2_t.real.to(dtype=to_world.dtype)
    c2_imag = c2_t.imag.to(dtype=to_world.dtype)

    # Scale columns of out_rotator by (c1, c2)
    scale_real = torch.stack([c1_real, c2_real], dim=-1).unsqueeze(-2)
    scale_imag = torch.stack([c1_imag, c2_imag], dim=-1).unsqueeze(-2)
    real = torch.matmul(out_rotator * scale_real, in_rotator)
    imag = torch.matmul(out_rotator * scale_imag, in_rotator)

    return jones_matrix_from_real_imag(real, imag)


def jones_vec_dot(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    r"""Hermitian dot product :math:`\mathbf{u}^H \mathbf{v}` of two 4D real Jones vectors."""
    u = _as_float_tensor(u)
    v = _as_float_tensor(v, dtype=u.dtype, device=u.device)
    u_real, u_imag = u[..., :2], u[..., 2:]
    v_real, v_imag = v[..., :2], v[..., 2:]
    a_real = dot(u_real, v_real) + dot(u_imag, v_imag)
    a_imag = dot(u_real, v_imag) - dot(u_imag, v_real)
    return torch.complex(a_real, a_imag)

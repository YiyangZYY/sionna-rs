#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Geometry utilities of Sionna RT.

Ported from ``sionna/rt/utils/geometry.py`` (Sionna RT 2.2.1).
All 3D vectors use shape ``(..., 3)`` and 3x3 matrices use shape ``(..., 3, 3)``.
"""

from __future__ import annotations

from typing import List, Tuple

import torch

from ..constants import EPSILON_FLOAT, PI
from .misc import _as_float_tensor, isclose, safe_atan2


def dot(
    a: torch.Tensor,
    b: torch.Tensor,
    keepdim: bool = False,
) -> torch.Tensor:
    """Dot product of vectors along the last dimension."""
    a = _as_float_tensor(a)
    b = _as_float_tensor(b, dtype=a.dtype, device=a.device)
    return torch.sum(a * b, dim=-1, keepdim=keepdim)


def cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """3D cross product of vectors along the last dimension."""
    a = _as_float_tensor(a)
    b = _as_float_tensor(b, dtype=a.dtype, device=a.device)
    a, b = torch.broadcast_tensors(a, b)
    return torch.linalg.cross(a, b, dim=-1)


def normalize(
    v: torch.Tensor,
    eps: float = 0.0,
) -> torch.Tensor:
    """Normalize vectors along the last dimension.

    Zero-norm vectors are returned as zero vectors without producing NaNs.
    """
    v = _as_float_tensor(v)
    norm = torch.linalg.norm(v, dim=-1, keepdim=True)
    if eps > 0.0:
        return v / norm.clamp_min(eps)
    safe_norm = torch.where(norm > 0.0, norm, torch.ones_like(norm))
    return torch.where(norm > 0.0, v / safe_norm, torch.zeros_like(v))


def phi_hat(phi: torch.Tensor | float) -> torch.Tensor:
    r"""Computes the spherical unit vector :math:`\hat{\boldsymbol{\varphi}}(\varphi)`."""
    phi = _as_float_tensor(phi)
    sin_phi = torch.sin(phi)
    cos_phi = torch.cos(phi)
    zeros = torch.zeros_like(phi)
    return torch.stack([-sin_phi, cos_phi, zeros], dim=-1)


def theta_hat(
    theta: torch.Tensor | float,
    phi: torch.Tensor | float,
) -> torch.Tensor:
    r"""Computes the spherical unit vector :math:`\hat{\boldsymbol{\theta}}(\theta, \varphi)`."""
    theta = _as_float_tensor(theta)
    phi = _as_float_tensor(phi, dtype=theta.dtype, device=theta.device)
    theta, phi = torch.broadcast_tensors(theta, phi)
    sin_theta = torch.sin(theta)
    cos_theta = torch.cos(theta)
    sin_phi = torch.sin(phi)
    cos_phi = torch.cos(phi)
    return torch.stack(
        [cos_theta * cos_phi, cos_theta * sin_phi, -sin_theta],
        dim=-1,
    )


def theta_phi_from_unit_vec(v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Computes zenith and azimuth angles :math:`(\theta, \varphi)` from unit vectors.

    At the poles ``v = (0, 0, +/-1)``, ``phi`` is set to 0.
    """
    v = _as_float_tensor(v)
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    rho_sqr = vx * vx + vy * vy
    rho = torch.where(
        rho_sqr > 0.0,
        torch.sqrt(rho_sqr.clamp_min(0.0)),
        torch.zeros_like(rho_sqr),
    )
    theta = safe_atan2(rho, vz)
    phi = torch.where(
        rho < EPSILON_FLOAT,
        torch.zeros_like(rho),
        safe_atan2(vy, vx),
    )
    return theta, phi


def r_hat(
    theta: torch.Tensor | float,
    phi: torch.Tensor | float,
) -> torch.Tensor:
    r"""Computes the spherical unit vector :math:`\hat{\mathbf{r}}(\theta, \varphi)`."""
    theta = _as_float_tensor(theta)
    phi = _as_float_tensor(phi, dtype=theta.dtype, device=theta.device)
    theta, phi = torch.broadcast_tensors(theta, phi)
    sin_theta = torch.sin(theta)
    cos_theta = torch.cos(theta)
    sin_phi = torch.sin(phi)
    cos_phi = torch.cos(phi)
    return torch.stack(
        [sin_theta * cos_phi, sin_theta * sin_phi, cos_theta],
        dim=-1,
    )


def angles_to_unit_vec(
    theta: torch.Tensor | float,
    phi: torch.Tensor | float,
) -> torch.Tensor:
    """Alias for :func:`r_hat`."""
    return r_hat(theta, phi)


def rotation_matrix(angles: torch.Tensor) -> torch.Tensor:
    r"""Computes the 3x3 rotation matrix for Euler angles :math:`(\alpha, \beta, \gamma)`.

    Implements 3GPP TR 38.901 Eq. (7.1-4) for rotations about ``(z, y, x)``.
    Input shape ``(..., 3)`` -> output shape ``(..., 3, 3)``.
    """
    angles = _as_float_tensor(angles)
    a, b, c = angles[..., 0], angles[..., 1], angles[..., 2]
    sin_a, cos_a = torch.sin(a), torch.cos(a)
    sin_b, cos_b = torch.sin(b), torch.cos(b)
    sin_c, cos_c = torch.sin(c), torch.cos(c)

    r_11 = cos_a * cos_b
    r_12 = cos_a * sin_b * sin_c - sin_a * cos_c
    r_13 = cos_a * sin_b * cos_c + sin_a * sin_c

    r_21 = sin_a * cos_b
    r_22 = sin_a * sin_b * sin_c + cos_a * cos_c
    r_23 = sin_a * sin_b * cos_c - cos_a * sin_c

    r_31 = -sin_b
    r_32 = cos_b * sin_c
    r_33 = cos_b * cos_c

    row1 = torch.stack([r_11, r_12, r_13], dim=-1)
    row2 = torch.stack([r_21, r_22, r_23], dim=-1)
    row3 = torch.stack([r_31, r_32, r_33], dim=-1)
    return torch.stack([row1, row2, row3], dim=-2)


def rotate(
    v: torch.Tensor,
    angles: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Rotate 3D vector(s) ``v`` by Euler ``angles`` ``(alpha, beta, gamma)``."""
    v = _as_float_tensor(v)
    angles = _as_float_tensor(angles, dtype=v.dtype, device=v.device)
    rot_mat = rotation_matrix(angles)
    if inverse:
        rot_mat = rot_mat.transpose(-1, -2)
    return torch.matmul(rot_mat, v.unsqueeze(-1)).squeeze(-1)


def look_at_orientation(
    position: torch.Tensor,
    target: torch.Tensor,
    target_desc: str = "object",
) -> torch.Tensor:
    r"""Computes orientation angles :math:`(\alpha, \beta, \gamma)` making local +x point toward ``target``."""
    position = _as_float_tensor(position)
    target = _as_float_tensor(target, dtype=position.dtype, device=position.device)
    x = target - position
    norm = torch.linalg.norm(x, dim=-1)
    if bool(torch.any(isclose(norm, 0.0)).item()):
        raise ValueError(
            f"The look-at target coincides with the {target_desc} position"
        )
    x = x / norm.unsqueeze(-1)
    theta, phi = theta_phi_from_unit_vec(x)
    beta = theta - PI / 2.0
    gamma = torch.zeros_like(phi)
    return torch.stack([phi, beta, gamma], dim=-1)


def rotate_vector_around_axis(
    x: torch.Tensor,
    u: torch.Tensor,
    theta: torch.Tensor | float,
) -> torch.Tensor:
    """Rotates vector ``x`` around unit axis ``u`` by angle ``theta`` (Rodrigues' formula)."""
    x = _as_float_tensor(x)
    u = _as_float_tensor(u, dtype=x.dtype, device=x.device)
    theta = _as_float_tensor(theta, dtype=x.dtype, device=x.device)
    sin_theta = torch.sin(theta).unsqueeze(-1)
    cos_theta = torch.cos(theta).unsqueeze(-1)

    u_dot_x = dot(u, x, keepdim=True)
    u_cross_x = cross(u, x)
    u_cross_x_cross_u = cross(u_cross_x, u)
    return u * u_dot_x + cos_theta * u_cross_x_cross_u + sin_theta * u_cross_x


def vector_plane_reflection(
    u: torch.Tensor,
    n: torch.Tensor,
    active: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mirror image of vector ``u`` with respect to a plane with unit normal ``n``."""
    u = _as_float_tensor(u)
    n = _as_float_tensor(n, dtype=u.dtype, device=u.device)
    reflected = u - 2.0 * dot(u, n, keepdim=True) * n
    if active is None:
        return reflected
    active_b = active.to(device=u.device, dtype=torch.bool)
    if active_b.ndim < reflected.ndim:
        active_b = active_b.unsqueeze(-1)
    return torch.where(active_b, reflected, u)


def reflection_direction(u: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Specular reflection direction of incident vector ``u`` off unit normal ``n``."""
    return vector_plane_reflection(u, n)


def point_plane_reflection(
    p: torch.Tensor,
    n: torch.Tensor,
    v: torch.Tensor,
    active: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mirror image of point ``p`` across the plane through ``v`` with unit normal ``n``."""
    p = _as_float_tensor(p)
    n = _as_float_tensor(n, dtype=p.dtype, device=p.device)
    v = _as_float_tensor(v, dtype=p.dtype, device=p.device)
    reflected = p - 2.0 * dot(p - v, n, keepdim=True) * n
    if active is None:
        return reflected
    active_b = active.to(device=p.device, dtype=torch.bool)
    if active_b.ndim < reflected.ndim:
        active_b = active_b.unsqueeze(-1)
    return torch.where(active_b, reflected, p)


def project_onto_plane(v: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Orthogonal projection of vector ``v`` onto the plane with unit normal ``n``."""
    v = _as_float_tensor(v)
    n = _as_float_tensor(n, dtype=v.dtype, device=v.device)
    return v - dot(v, n, keepdim=True) * n


def component_transform(
    e_s: torch.Tensor,
    e_p: torch.Tensor,
    e_s_prime: torch.Tensor,
    e_p_prime: torch.Tensor,
) -> torch.Tensor:
    """2x2 change-of-basis matrix from ``(e_s, e_p)`` to ``(e_s_prime, e_p_prime)``."""
    r_11 = dot(e_s_prime, e_s)
    r_12 = dot(e_s_prime, e_p)
    r_21 = dot(e_p_prime, e_s)
    r_22 = dot(e_p_prime, e_p)
    row1 = torch.stack([r_11, r_12], dim=-1)
    row2 = torch.stack([r_21, r_22], dim=-1)
    return torch.stack([row1, row2], dim=-2)


def concat_points(
    points: List[torch.Tensor],
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Concatenates non-empty ``(N_i, 3)`` point tensors along dimension 0."""
    non_empty = [p for p in points if p.numel() > 0]
    if len(non_empty) == 0:
        return torch.empty((0, 3), dtype=dtype, device=device)
    if len(non_empty) == 1:
        return non_empty[0]
    return torch.cat(non_empty, dim=0)

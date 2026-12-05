#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Electromagnetics utilities of Sionna RT.

Ported from ``sionna/rt/utils/electromagnetics.py`` (Sionna RT 2.2.1).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

from ..constants import PI, VACUUM_PERMITTIVITY
from .jones import jones_matrix_rotator, jones_matrix_to_world_implicit
from .misc import _as_float_tensor, _complex_dtype_for, complex_sqrt, cpx_mul

__all__ = [
    "complex_relative_permittivity",
    "fresnel_sin_cos_angles",
    "fresnel_reflection_coefficients_simplified",
    "fresnel_transmission_coefficients_simplified",
    "itu_coefficients_single_layer_slab",
    "itu_coefficients_thin_sheet",
    "fresnel",
    "fresnel_integral",
    "f_utd",
    "cot_times_f_utd",
    "jones_matrix_to_world_implicit",
    "jones_matrix_rotator",
]


def complex_relative_permittivity(
    eta_r: torch.Tensor | float,
    sigma: torch.Tensor | float,
    omega: torch.Tensor | float,
) -> torch.Tensor:
    r"""Computes the complex relative permittivity :math:`\eta = \varepsilon_r - j \frac{\sigma}{\omega \varepsilon_0}`."""
    eta_r = _as_float_tensor(eta_r)
    sigma = _as_float_tensor(sigma, dtype=eta_r.dtype, device=eta_r.device)
    omega = _as_float_tensor(omega, dtype=eta_r.dtype, device=eta_r.device)
    eta_i = sigma / (omega * VACUUM_PERMITTIVITY)
    eta_r, eta_i = torch.broadcast_tensors(eta_r, eta_i)
    return torch.complex(eta_r, -eta_i)


def fresnel_sin_cos_angles(
    cos_theta: torch.Tensor | float,
    eta: torch.Tensor | complex,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Computes incident and transmitted ``(sin_theta_1, cos_theta_1, sin_theta_2, cos_theta_2)`` via Snell's law."""
    cos_theta_1 = _as_float_tensor(cos_theta)
    sin_theta_1_sqr = (1.0 - cos_theta_1 * cos_theta_1).clamp_min(0.0)
    sin_theta_1 = torch.sqrt(sin_theta_1_sqr)

    cdtype = _complex_dtype_for(cos_theta_1.dtype)
    eta_c = torch.as_tensor(eta, dtype=cdtype, device=cos_theta_1.device)
    sin_theta_2 = sin_theta_1.to(cdtype) / complex_sqrt(eta_c)
    cos_theta_2 = complex_sqrt(1.0 - sin_theta_1_sqr.to(cdtype) / eta_c)
    return sin_theta_1, cos_theta_1, sin_theta_2, cos_theta_2


def fresnel_reflection_coefficients_simplified(
    cos_theta: torch.Tensor | float,
    eta: torch.Tensor | complex,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Computes Fresnel TE and TM reflection coefficients for incidence from vacuum."""
    cos_theta = _as_float_tensor(cos_theta)
    cdtype = _complex_dtype_for(cos_theta.dtype)
    eta = torch.as_tensor(eta, dtype=cdtype, device=cos_theta.device)

    sin_theta_sqr = 1.0 - cos_theta * cos_theta
    a = complex_sqrt(eta - sin_theta_sqr)
    cos_c = cos_theta.to(cdtype)

    r_te = (cos_c - a) / (cos_c + a)
    r_tm = (eta * cos_c - a) / (eta * cos_c + a)
    return r_te, r_tm


def fresnel_transmission_coefficients_simplified(
    cos_theta: torch.Tensor | float,
    eta: torch.Tensor | complex,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Computes single-interface Fresnel TE and TM transmission coefficients from vacuum."""
    cos_theta = _as_float_tensor(cos_theta)
    cdtype = _complex_dtype_for(cos_theta.dtype)
    eta = torch.as_tensor(eta, dtype=cdtype, device=cos_theta.device)

    sin_theta_sqr = 1.0 - cos_theta * cos_theta
    a = complex_sqrt(eta - sin_theta_sqr)
    cos_c = cos_theta.to(cdtype)
    sqrt_eta = complex_sqrt(eta)

    t_te = (2.0 * cos_c) / (cos_c + a)
    t_tm = (2.0 * sqrt_eta * cos_c) / (eta * cos_c + a)
    return t_te, t_tm


def itu_coefficients_single_layer_slab(
    cos_theta: torch.Tensor | float,
    eta: torch.Tensor | complex,
    d: torch.Tensor | float,
    wavelength: torch.Tensor | float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Single-layer slab Fresnel TE/TM reflection and transmission coefficients (ITU-R P.2040-4 Eqs. 43-44)."""
    cos_theta = _as_float_tensor(cos_theta)
    cdtype = _complex_dtype_for(cos_theta.dtype)
    eta = torch.as_tensor(eta, dtype=cdtype, device=cos_theta.device)
    d = _as_float_tensor(d, dtype=cos_theta.dtype, device=cos_theta.device)
    wavelength = _as_float_tensor(wavelength, dtype=cos_theta.dtype, device=cos_theta.device)

    sin_theta_sqr = 1.0 - cos_theta * cos_theta
    q = (2.0 * PI * d / wavelength) * complex_sqrt(eta - sin_theta_sqr)

    r_te_p, r_tm_p = fresnel_reflection_coefficients_simplified(cos_theta, eta)
    r_te_p_sqr = r_te_p * r_te_p
    r_tm_p_sqr = r_tm_p * r_tm_p

    exp_j_q = torch.exp(-1j * q)
    exp_j_2q = torch.exp(-2j * q)

    inv_denom_te = 1.0 / (1.0 - r_te_p_sqr * exp_j_2q)
    inv_denom_tm = 1.0 / (1.0 - r_tm_p_sqr * exp_j_2q)

    r_te = r_te_p * (1.0 - exp_j_2q) * inv_denom_te
    r_tm = r_tm_p * (1.0 - exp_j_2q) * inv_denom_tm
    t_te = (1.0 - r_te_p_sqr) * exp_j_q * inv_denom_te
    t_tm = (1.0 - r_tm_p_sqr) * exp_j_q * inv_denom_tm
    return r_te, r_tm, t_te, t_tm


def itu_coefficients_thin_sheet(
    cos_theta: torch.Tensor | float,
    eta: torch.Tensor | complex,
    d: torch.Tensor | float,
    wavelength: torch.Tensor | float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Thin-sheet (single-layer slab in thin limit, ITU-R P.2040) TE/TM reflection and transmission coefficients."""
    return itu_coefficients_single_layer_slab(cos_theta, eta, d, wavelength)


# Boersma polynomial coefficients (ITU-R P.526-15 Section 2.7)
_BOERSMA_A = (
    +1.595769140,
    -0.000001702,
    -6.808568854,
    -0.000576361,
    +6.920691902,
    -0.016898657,
    -3.050485660,
    -0.075752419,
    +0.850663781,
    -0.025639041,
    -0.150230960,
    +0.034404779,
)
_BOERSMA_B = (
    -0.000000033,
    +4.255387524,
    -0.000092810,
    -7.780020400,
    -0.009520895,
    +5.075161298,
    -0.138341947,
    -1.363729124,
    -0.403349276,
    +0.702222016,
    -0.216195929,
    +0.019547031,
)
_BOERSMA_C = (
    +0.000000000,
    -0.024933975,
    +0.000003936,
    +0.005770956,
    +0.000689892,
    -0.009497136,
    +0.011948809,
    -0.006748873,
    +0.000246420,
    +0.002102967,
    -0.001217930,
    +0.000233939,
)
_BOERSMA_D = (
    +0.199471140,
    +0.000000023,
    -0.009351341,
    +0.000023006,
    +0.004851466,
    +0.001903218,
    -0.017122914,
    +0.029064067,
    -0.027928955,
    +0.016497308,
    -0.005598515,
    +0.000838386,
)


def fresnel(x: torch.Tensor | float) -> torch.Tensor:
    r"""Computes the complex-valued Fresnel integral :math:`F_c(x) = C(x) + j S(x)`.

    Uses the Boersma polynomial approximation from ITU-R P.526-15 Section 2.7,
    matching Sionna RT 2.2.1's ``fresnel(x)``.
    """
    x = _as_float_tensor(x)
    x_pos = x > 0.0
    x_abs = torch.abs(x)

    cond = x_abs < 4.0
    safe_x = torch.where(cond, torch.ones_like(x_abs), x_abs)
    arg = torch.where(cond, x_abs / 4.0, 4.0 / safe_x)

    r_part = torch.zeros_like(x_abs)
    i_part = torch.zeros_like(x_abs)
    arg_pow_n = torch.ones_like(x_abs)

    for idx in range(12):
        if idx > 0:
            arg_pow_n = arg_pow_n * arg
        ac = torch.where(cond, _BOERSMA_A[idx], _BOERSMA_C[idx])
        bd = torch.where(cond, _BOERSMA_B[idx], _BOERSMA_D[idx])
        r_part = r_part + ac * arg_pow_n
        i_part = i_part - bd * arg_pow_n

    arg_sqrt = torch.sqrt(arg.clamp_min(0.0))
    r_part = r_part * arg_sqrt
    i_part = i_part * arg_sqrt

    sin_arg = torch.sin(x_abs)
    cos_arg = torch.cos(x_abs)
    f_r, f_i = cpx_mul((cos_arg, sin_arg), (r_part, i_part))

    c = torch.where(cond, f_r, f_r + 0.5)
    s = torch.where(cond, f_i, f_i + 0.5)

    c = torch.where(x_pos, c, -c)
    s = torch.where(x_pos, s, -s)
    return torch.complex(c, s)


def fresnel_integral(x: torch.Tensor | float) -> torch.Tensor:
    """Alias for :func:`fresnel`."""
    return fresnel(x)


def f_utd(x: torch.Tensor | float) -> torch.Tensor:
    r"""Computes the UTD transition function :math:`F(x) = \sqrt{\frac{\pi x}{2}} e^{jx}(1 + j - 2j F_c^*(x))`."""
    x = _as_float_tensor(x)
    cdtype = _complex_dtype_for(x.dtype)
    one_plus_j = torch.complex(torch.ones_like(x), torch.ones_like(x))
    two_j = torch.complex(torch.zeros_like(x), torch.full_like(x, 2.0))
    f = one_plus_j - two_j * torch.conj(fresnel(x))
    f = f * torch.sqrt((PI * x / 2.0).clamp_min(0.0)).to(cdtype)
    f = f * torch.exp(torch.complex(torch.zeros_like(x), x))
    return f


def cot_times_f_utd(
    psi: torch.Tensor | float,
    x: torch.Tensor | float,
    n: torch.Tensor | float,
    kl: torch.Tensor | float,
) -> torch.Tensor:
    r"""Evaluates :math:`\cot(\psi)\,F(x)` with finite UTD boundary limit."""
    psi = _as_float_tensor(psi)
    x = _as_float_tensor(x, dtype=psi.dtype, device=psi.device)
    n = _as_float_tensor(n, dtype=psi.dtype, device=psi.device)
    kl = _as_float_tensor(kl, dtype=psi.dtype, device=psi.device)
    psi, x, n, kl = torch.broadcast_tensors(psi, x, n, kl)

    sin_psi = torch.sin(psi)
    cos_psi = torch.cos(psi)
    abs_sin = torch.abs(sin_psi)

    x_safe = x.clamp_min(0.0)
    sqrt_x = torch.sqrt(x_safe)
    f = f_utd(x_safe)

    g_val = math.sqrt(0.5 * PI)
    g_limit = torch.complex(
        torch.full_like(x_safe, g_val),
        torch.full_like(x_safe, g_val),
    )
    x_eps = 1e-10
    safe_sqrt_x = torch.where(x_safe > x_eps, sqrt_x, torch.ones_like(sqrt_x))
    g = torch.where(x_safe > x_eps, f / safe_sqrt_x, g_limit)

    sgn = torch.where(sin_psi >= 0.0, torch.ones_like(sin_psi), -torch.ones_like(sin_psi))
    r_limit = n * torch.sqrt((2.0 * kl).clamp_min(0.0)) * sgn
    sin_eps = math.sqrt(torch.finfo(psi.dtype).eps)
    at_pole = (abs_sin <= sin_eps) & (x_safe <= sin_eps)
    safe_sin = torch.where(at_pole, torch.ones_like(sin_psi), sin_psi)
    r = torch.where(at_pole, r_limit, sqrt_x / safe_sin)

    return cos_psi * r * g

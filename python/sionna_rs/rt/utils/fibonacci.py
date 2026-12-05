#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Fibonacci lattice generation utilities.

Ported from ``sionna/rt/utils/fibonacci.py`` and ``mi.warp.square_to_uniform_sphere``
(Sionna RT 2.2.1).
"""

from __future__ import annotations

import math
from numbers import Integral

import torch

from ..constants import PI


def fibonacci_lattice_2d(
    num_points: int,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    r"""Generates a Fibonacci lattice of size ``num_points`` on :math:`[0, 1]^2`.

    Returns tensor of shape ``[num_points, 2]`` matching Sionna RT 2.2.1's
    ``fibonacci_lattice(num_points)``.
    """
    if isinstance(num_points, bool) or not isinstance(num_points, Integral):
        raise TypeError("`num_points` must be an integer")
    if num_points < 1:
        raise ValueError("`num_points` must be greater than or equal to one")
    if num_points == 1:
        return torch.tensor([[0.5, 0.5]], dtype=dtype, device=device)

    golden_ratio = (1.0 + math.sqrt(5.0)) / 2.0
    ns = torch.arange(0, num_points, dtype=torch.float64, device=device)
    x = ns / golden_ratio
    x = x - torch.floor(x)
    y = ns / (num_points - 1)
    return torch.stack([x, y], dim=-1).to(dtype=dtype)


def square_to_uniform_sphere(samples: torch.Tensor) -> torch.Tensor:
    r"""Maps 2D samples on :math:`[0, 1]^2` uniformly onto the unit sphere :math:`S^2`.

    Matches Mitsuba's ``mi.warp.square_to_uniform_sphere``:
    ``z = 1 - 2*y``, ``r = sqrt(max(0, 1 - z^2))``, ``phi = 2*pi*x``.
    """
    x = samples[..., 0]
    y = samples[..., 1]
    z = 1.0 - 2.0 * y
    r = torch.sqrt((1.0 - z * z).clamp_min(0.0))
    phi = 2.0 * PI * x
    return torch.stack([r * torch.cos(phi), r * torch.sin(phi), z], dim=-1)


def fibonacci_lattice(
    num_points: int,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    r"""Generates ``num_points`` quasi-uniform unit vectors on the sphere :math:`S^2`.

    Returns tensor of shape ``[num_points, 3]`` matching
    ``mi.warp.square_to_uniform_sphere(sionna.rt.utils.fibonacci_lattice(num_points))``.
    """
    samples_2d = fibonacci_lattice_2d(num_points, dtype=dtype, device=device)
    return square_to_uniform_sphere(samples_2d)

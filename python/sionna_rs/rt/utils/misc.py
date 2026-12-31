#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Miscellaneous utilities for Sionna RT.

Ported from ``sionna/rt/utils/misc.py`` and ``sionna/rt/utils/complex.py``
(Sionna RT 2.2.1).
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

from ..constants import PI


def _as_float_tensor(
    x,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Convert input to a floating-point PyTorch tensor."""
    if isinstance(x, torch.Tensor):
        target_dtype = dtype if dtype is not None else (
            x.dtype if x.is_floating_point() else torch.float32
        )
        target_device = device if device is not None else x.device
        if x.dtype == target_dtype and x.device == torch.device(target_device):
            return x
        return x.to(dtype=target_dtype, device=target_device)
    target_dtype = dtype if dtype is not None else torch.float32
    # Build scalar constants (e.g. polarization angles) on the device.
    # A copy from pageable host memory is illegal during CUDA Graph capture.
    if isinstance(x, (int, float)) and device is not None and torch.device(device).type == "cuda":
        return torch.full((), x, dtype=target_dtype, device=device)
    return torch.as_tensor(x, dtype=target_dtype, device=device)


def _complex_dtype_for(real_dtype: torch.dtype) -> torch.dtype:
    """Return the complex dtype matching a real floating-point dtype."""
    if real_dtype == torch.float64:
        return torch.complex128
    return torch.complex64


def complex_sqrt(x: torch.Tensor) -> torch.Tensor:
    r"""Computes the principal square root of a complex tensor.

    Uses ``torch.sqrt`` for cancellation-free accuracy when ``|Im(x)| << Re(x)``,
    matching Sionna RT's branch cut (negative real numbers map to ``+j * sqrt(|x|)``).

    :param x: Complex-valued tensor (or real tensor cast to complex).
    """
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x, dtype=torch.complex64)
    if not x.is_complex():
        x = x.to(_complex_dtype_for(x.dtype))
    return torch.sqrt(x)


def isclose(
    a: torch.Tensor | float,
    b: torch.Tensor | float,
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> torch.Tensor:
    r"""Element-wise closeness test matching Sionna RT's ``isclose``."""
    if isinstance(a, torch.Tensor) and not isinstance(b, torch.Tensor):
        b = _as_float_tensor(b, dtype=a.dtype, device=a.device)
    elif isinstance(b, torch.Tensor) and not isinstance(a, torch.Tensor):
        a = _as_float_tensor(a, dtype=b.dtype, device=b.device)
    else:
        a = _as_float_tensor(a)
        b = _as_float_tensor(b, dtype=a.dtype, device=a.device)

    close = torch.abs(a - b) < (atol + torch.abs(b) * rtol)
    close = close & ~torch.isinf(b)
    close = close & ~(torch.isnan(a) | torch.isnan(b))
    return close


def log10(x: torch.Tensor | float) -> torch.Tensor:
    """Evaluates the base-10 logarithm."""
    x = _as_float_tensor(x)
    return torch.log(x) / math.log(10.0)


def sinc(x: torch.Tensor | float) -> torch.Tensor:
    r"""Evaluates the normalized sinc function :math:`\sin(\pi x)/(\pi x)`."""
    x = _as_float_tensor(x)
    px = PI * x
    return torch.where(px == 0.0, torch.ones_like(px), torch.sin(px) / px)


def watt_to_dbm(x: torch.Tensor | float) -> torch.Tensor:
    """Converts Watt to dBm: ``30 + 10 * log10(x)``."""
    return log10(x) * 10.0 + 30.0


def dbm_to_watt(x: torch.Tensor | float) -> torch.Tensor:
    """Converts dBm to Watt: ``10 ** ((x - 30) / 10)``."""
    x = _as_float_tensor(x)
    return torch.pow(10.0, (x - 30.0) / 10.0)


def sigmoid(x: torch.Tensor | float) -> torch.Tensor:
    """Numerically stable sigmoid clipped to ``[-80, 80]``."""
    x = _as_float_tensor(x).clamp(-80.0, 80.0)
    return torch.sigmoid(x)


def subcarrier_frequencies(
    num_subcarriers: int,
    subcarrier_spacing: float,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Compute the baseband frequencies of ``num_subcarriers`` subcarriers."""
    if num_subcarriers % 2 == 0:
        start = -num_subcarriers // 2
        limit = num_subcarriers // 2
    else:
        start = -(num_subcarriers - 1) // 2
        limit = (num_subcarriers - 1) // 2 + 1
    frequencies = torch.arange(start, limit, dtype=dtype, device=device)
    return frequencies * subcarrier_spacing


def map_angle_to_canonical_range(x: torch.Tensor | float) -> torch.Tensor:
    r"""Maps an angle to the canonical range :math:`[0, 2\pi)`."""
    x = _as_float_tensor(x)
    two_pi = 2.0 * PI
    return x - two_pi * torch.floor(x / two_pi)


def safe_atan2(
    y: torch.Tensor | float,
    x: torch.Tensor | float,
) -> torch.Tensor:
    """Safe ``atan2(y, x)`` that returns 0 (with finite gradient) at ``(0, 0)``."""
    if isinstance(y, torch.Tensor) and not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x, dtype=y.dtype, device=y.device)
    elif isinstance(x, torch.Tensor) and not isinstance(y, torch.Tensor):
        y = torch.as_tensor(y, dtype=x.dtype, device=x.device)
    else:
        y = _as_float_tensor(y)
        x = _as_float_tensor(x, dtype=y.dtype, device=y.device)
    both_zero = (x == 0.0) & (y == 0.0)
    safe_x = torch.where(both_zero, torch.ones_like(x), x)
    return torch.where(both_zero, torch.zeros_like(y), torch.atan2(y, safe_x))


def cot(x: torch.Tensor | float) -> torch.Tensor:
    """Computes the cotangent ``1 / tan(x)``."""
    x = _as_float_tensor(x)
    return 1.0 / torch.tan(x)


def cpx_mul(
    a: Tuple[torch.Tensor, torch.Tensor],
    b: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Element-wise multiplication of two (real, imag) tuples."""
    re = a[0] * b[0] - a[1] * b[1]
    im = a[0] * b[1] + a[1] * b[0]
    return re, im

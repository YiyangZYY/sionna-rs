#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Classes and functions related to Cross-Polarization Matrices (CPM).

Ported from ``sionna/rt/rcs/cpm.py`` (Sionna RT 2.2.1).
Pure PyTorch implementation with zero Mitsuba or Dr.Jit dependencies.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Tuple

import torch

CPMCallable = Callable[
    [torch.Tensor, torch.Tensor, int],
    Tuple[torch.Tensor, torch.Tensor],
]

# Global registry mapping names to CPM callables.
cpm_registry: Dict[str, CPMCallable] = {}

_LN_10_OVER_20 = 0.05 * math.log(10.0)


def register_cpm(name: str, cpm_callable: CPMCallable) -> None:
    """Register a cross-polarization matrix (CPM) callable under ``name``."""
    if not isinstance(name, str):
        raise ValueError("`name` must be a string")
    if not callable(cpm_callable):
        raise ValueError("`cpm_callable` must be a callable")
    cpm_registry[name] = cpm_callable


def unregister_cpm(name: str) -> None:
    """Unregister a previously registered CPM callable."""
    if not isinstance(name, str):
        raise ValueError("`name` must be a string")
    if name not in cpm_registry:
        raise KeyError(f"CPM callable '{name}' is not registered")
    del cpm_registry[name]


def get_cpm(name: str) -> CPMCallable:
    """Return a registered CPM callable."""
    if not isinstance(name, str):
        raise ValueError("`name` must be a string")
    try:
        return cpm_registry[name]
    except KeyError as err:
        raise ValueError(f"CPM callable {name} not found") from err


def _resolve_cpm(cpm: str | CPMCallable) -> CPMCallable:
    """Resolve a registered CPM name or callable to a callable."""
    if isinstance(cpm, str):
        return get_cpm(cpm)
    if callable(cpm):
        return cpm
    raise ValueError("CPM must be callable or string")


class ConstantCPM:
    r"""Direction-independent unitary real cross-polarization matrix callable.

    .. math::
        \mathbf{W} = \frac{1}{\sqrt{1 + \beta^2}}
        \begin{bmatrix} 1 & -\beta \\ \beta & 1 \end{bmatrix},
        \qquad \beta = 10^{-\text{XPR}_{\text{dB}} / 20}

    Parameters
    ----------
    xpr_db : float or torch.Tensor or None, default None
        Cross-polarization ratio [dB]. ``None`` corresponds to infinite XPR
        (identity matrix, no depolarization).
    """

    def __init__(self, xpr_db: float | torch.Tensor | None = None) -> None:
        self._xpr_db: torch.Tensor | None = None
        self.xpr_db = xpr_db

    @property
    def xpr_db(self) -> torch.Tensor | None:
        """Cross-polarization ratio [dB], or ``None`` for no depolarization."""
        return self._xpr_db

    @xpr_db.setter
    def xpr_db(self, xpr_db: float | torch.Tensor | None) -> None:
        if xpr_db is None:
            self._xpr_db = None
        elif isinstance(xpr_db, torch.Tensor):
            self._xpr_db = xpr_db
        else:
            self._xpr_db = torch.tensor(float(xpr_db), dtype=torch.float32)

    def __call__(
        self,
        k_i: torch.Tensor,
        k_s: torch.Tensor,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate constant CPM for incident ``k_i`` and scattered ``k_s``."""
        del k_s, seed
        batch_shape = k_i.shape[:-1]
        dtype = k_i.dtype
        device = k_i.device
        zero = torch.zeros(batch_shape, dtype=dtype, device=device)

        if self._xpr_db is None:
            co = zero + 1.0
            cross = zero
        else:
            xpr = self._xpr_db.to(dtype=dtype, device=device)
            beta = torch.exp(-_LN_10_OVER_20 * xpr)
            norm = torch.rsqrt(1.0 + beta * beta)
            co = zero + norm
            cross = zero + beta * norm

        row0 = torch.stack([co, -cross], dim=-1)
        row1 = torch.stack([cross, co], dim=-1)
        real = torch.stack([row0, row1], dim=-2)
        imag = torch.zeros_like(real)
        return real, imag

#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""CPM callables of 3GPP TR 38.901, clause 7.9.2.2.

Ported from ``sionna/rt/rcs/tr38901/cpm.py`` (Sionna RT 2.2.1).
Pure PyTorch implementation with zero Mitsuba or Dr.Jit dependencies.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch

from .random_draws import (
    STREAM_PHASE_CROSS,
    STREAM_PHASE_PHI_PHI,
    STREAM_PHASE_THETA_THETA,
    STREAM_XPR,
    direction_keys,
    gaussian,
    phase,
)

_LN_10_OVER_20 = 0.05 * math.log(10.0)


class TR38901CPM:
    r"""3GPP TR 38.901 clause 7.9.2.2 cross-polarization matrix callable."""

    def __init__(
        self,
        xpr_db: float | None = None,
        xpr_std_db: float = 0.0,
        random_phases: bool = False,
        random_xpr: bool = False,
    ) -> None:
        self._xpr_db = None if xpr_db is None else float(xpr_db)
        self._xpr_std_db = float(xpr_std_db)
        if self._xpr_std_db < 0.0:
            raise ValueError("`xpr_std_db` must be non-negative")

        self._beta = 0.0 if self._xpr_db is None else 10.0 ** (-0.05 * self._xpr_db)
        self._random_phases: bool = False
        self._random_xpr: bool = False
        self.random_phases = random_phases
        self.random_xpr = random_xpr

    @property
    def xpr_db(self) -> float | None:
        return self._xpr_db

    @property
    def xpr_std_db(self) -> float:
        return self._xpr_std_db

    @property
    def random_phases(self) -> bool:
        return self._random_phases

    @random_phases.setter
    def random_phases(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError("`random_phases` must be a bool")
        self._random_phases = value

    @property
    def random_xpr(self) -> bool:
        return self._random_xpr

    @random_xpr.setter
    def random_xpr(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError("`random_xpr` must be a bool")
        self._random_xpr = value

    def __call__(
        self,
        k_i: torch.Tensor,
        k_s: torch.Tensor,
        seed: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_shape = k_i.shape[:-1]
        dtype = k_i.dtype
        device = k_i.device

        draw_xpr = self._random_xpr and (self._xpr_db is not None)
        if not (draw_xpr or self._random_phases):
            return self._real_matrix(self._beta, batch_shape, dtype, device)

        key, key_cross, key_cross_rev = direction_keys(k_i, k_s, seed)

        if draw_xpr:
            assert self._xpr_db is not None
            xpr_db = gaussian(
                key, STREAM_XPR, self._xpr_db, self._xpr_std_db, dtype=dtype, device=device
            )
            beta: float | torch.Tensor = torch.exp(-_LN_10_OVER_20 * xpr_db)
        else:
            beta = self._beta

        if not self._random_phases:
            return self._real_matrix(beta, batch_shape, dtype, device)

        ph_tt = phase(key, STREAM_PHASE_THETA_THETA, dtype=dtype, device=device)
        ph_pp = phase(key, STREAM_PHASE_PHI_PHI, dtype=dtype, device=device)
        ph_tp = phase(key_cross, STREAM_PHASE_CROSS, dtype=dtype, device=device)
        ph_pt = phase(key_cross_rev, STREAM_PHASE_CROSS, dtype=dtype, device=device)

        real = torch.stack(
            [
                torch.stack([torch.cos(ph_tt), beta * torch.cos(ph_tp)], dim=-1),
                torch.stack([beta * torch.cos(ph_pt), torch.cos(ph_pp)], dim=-1),
            ],
            dim=-2,
        )
        imag = torch.stack(
            [
                torch.stack([torch.sin(ph_tt), beta * torch.sin(ph_tp)], dim=-1),
                torch.stack([beta * torch.sin(ph_pt), torch.sin(ph_pp)], dim=-1),
            ],
            dim=-2,
        )
        return real, imag

    @staticmethod
    def _real_matrix(
        beta: float | torch.Tensor,
        batch_shape: Tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        zero = torch.zeros(batch_shape, dtype=dtype, device=device)
        co = zero + 1.0
        cross = zero + beta
        real = torch.stack(
            [torch.stack([co, cross], dim=-1), torch.stack([cross, co], dim=-1)],
            dim=-2,
        )
        return real, torch.zeros_like(real)

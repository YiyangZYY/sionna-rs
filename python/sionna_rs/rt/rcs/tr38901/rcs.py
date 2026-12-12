#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""RCS callables of 3GPP TR 38.901, clause 7.9.2.1.

Ported from ``sionna/rt/rcs/tr38901/rcs.py`` (Sionna RT 2.2.1).
Pure PyTorch implementation with zero Mitsuba or Dr.Jit dependencies.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import torch

from sionna_rs.rt.utils.geometry import cross, dot, theta_phi_from_unit_vec

from .parameters import LobeParameters
from .random_draws import STREAM_SIGMA_S, direction_keys, gaussian

_MIN_COS_HALF_BETA = 1e-12
_INV_LN_10 = 1.0 / math.log(10.0)
_LN_10_OVER_10 = 0.1 * math.log(10.0)
_LN_10_OVER_20 = 0.05 * math.log(10.0)
_SIGMA_S_NUM_STD = 3.0
_DEG2RAD = math.pi / 180.0
_TWO_PI = 2.0 * math.pi


def _wrap_to_two_pi(angle: torch.Tensor) -> torch.Tensor:
    wrapped = angle - _TWO_PI * torch.floor(angle / _TWO_PI)
    return torch.where(wrapped < _TWO_PI, wrapped, torch.zeros_like(wrapped))


def _wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    return _wrap_to_two_pi(angle + math.pi) - math.pi


class TR38901RCS:
    r"""3GPP TR 38.901 clause 7.9.2.1 bistatic RCS callable."""

    def __init__(
        self,
        lobes: Sequence[LobeParameters],
        k1: float = 0.0,
        k2: float = 0.0,
        sigma_m_db: float = 0.0,
        sigma_s_std_db: float = 0.0,
        random_sigma_s: bool = False,
    ) -> None:
        self._lobes = tuple(lobes)
        self._k1 = float(k1)
        self._k2 = float(k2)
        self._sigma_m_db = float(sigma_m_db)
        self._sigma_s_std_db = float(sigma_s_std_db)
        if self._sigma_s_std_db < 0.0:
            raise ValueError("`sigma_s_std_db` must be non-negative")

        self._sigma_s_mean_db = -_LN_10_OVER_20 * (self._sigma_s_std_db ** 2)
        self._sigma_s_max_db = (
            self._sigma_s_mean_db + _SIGMA_S_NUM_STD * self._sigma_s_std_db
        )
        self._random_sigma_s: bool = False
        self.random_sigma_s = random_sigma_s

    @property
    def lobes(self) -> Tuple[LobeParameters, ...]:
        return self._lobes

    @property
    def sigma_s_std_db(self) -> float:
        return self._sigma_s_std_db

    @property
    def random_sigma_s(self) -> bool:
        return self._random_sigma_s

    @random_sigma_s.setter
    def random_sigma_s(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError("`random_sigma_s` must be a bool")
        self._random_sigma_s = value

    def __call__(
        self,
        k_i: torch.Tensor,
        k_s: torch.Tensor,
        seed: int = 0,
    ) -> torch.Tensor:
        sigma_db = self.sigma_md_db(k_i, k_s) + self.sigma_s_db(k_i, k_s, seed)
        return torch.exp(_LN_10_OVER_10 * sigma_db)

    def sigma_s_db(
        self,
        k_i: torch.Tensor,
        k_s: torch.Tensor,
        seed: int = 0,
    ) -> torch.Tensor:
        if not self._random_sigma_s:
            return torch.zeros(k_i.shape[:-1], dtype=k_i.dtype, device=k_i.device)
        key, _, _ = direction_keys(k_i, k_s, seed)
        draw = gaussian(
            key,
            STREAM_SIGMA_S,
            self._sigma_s_mean_db,
            self._sigma_s_std_db,
            dtype=k_i.dtype,
            device=k_i.device,
        )
        return draw.clamp_max(self._sigma_s_max_db)

    def sigma_md_db(self, k_i: torch.Tensor, k_s: torch.Tensor) -> torch.Tensor:
        d_i = -k_i
        d_s = k_s
        beta = torch.atan2(torch.linalg.norm(cross(d_i, d_s), dim=-1), dot(d_i, d_s))

        if not self._lobes:
            return self._sigma_m_db - 3.0 * torch.sin(0.5 * beta)

        bisector = d_i + d_s
        bisector_norm = torch.linalg.norm(bisector, dim=-1, keepdim=True)
        z_up = torch.zeros_like(bisector)
        z_up[..., 2] = 1.0
        bisector = torch.where(
            bisector_norm > _MIN_COS_HALF_BETA,
            bisector / bisector_norm.clamp_min(_MIN_COS_HALF_BETA),
            z_up,
        )
        theta, phi = theta_phi_from_unit_vec(bisector)
        return self._sigma_md_db_model_2(beta, theta, phi)

    def _sigma_md_db_model_2(
        self,
        beta: torch.Tensor,
        theta: torch.Tensor,
        phi: torch.Tensor,
    ) -> torch.Tensor:
        cos_half_beta = torch.cos(0.5 * beta).clamp_min(_MIN_COS_HALF_BETA)
        bistatic_db = (
            -self._k1 * torch.sin(0.5 * self._k2 * beta)
            + 5.0 * _INV_LN_10 * torch.log(cos_half_beta)
        )

        sigma_md_db: torch.Tensor | None = None
        for lobe in self._lobes:
            value = self._lobe_sigma_md_db(lobe, theta, phi, bistatic_db)
            if sigma_md_db is None:
                sigma_md_db = value
            else:
                sigma_md_db = torch.where(
                    self._in_range(lobe, theta, phi), value, sigma_md_db
                )
        assert sigma_md_db is not None
        return sigma_md_db

    @staticmethod
    def _lobe_sigma_md_db(
        lobe: LobeParameters,
        theta: torch.Tensor,
        phi: torch.Tensor,
        bistatic_db: torch.Tensor,
    ) -> torch.Tensor:
        sigma_max = lobe.sigma_max
        theta_offset = theta - lobe.theta_center * _DEG2RAD
        sigma_v_db = -torch.clamp(
            12.0 * (theta_offset / (lobe.theta_3db * _DEG2RAD)) ** 2,
            max=sigma_max,
        )
        if lobe.azimuth_dependent:
            assert lobe.phi_center is not None and lobe.phi_3db is not None
            phi_offset = _wrap_to_pi(phi - lobe.phi_center * _DEG2RAD)
            sigma_h_db = -torch.clamp(
                12.0 * (phi_offset / (lobe.phi_3db * _DEG2RAD)) ** 2,
                max=sigma_max,
            )
        else:
            sigma_h_db = torch.zeros_like(sigma_v_db)

        pattern_db = lobe.g_max - torch.clamp(-(sigma_v_db + sigma_h_db), max=sigma_max)
        return torch.clamp(pattern_db + bistatic_db, min=lobe.floor)

    @staticmethod
    def _in_range(
        lobe: LobeParameters, theta: torch.Tensor, phi: torch.Tensor
    ) -> torch.Tensor:
        theta_lo, theta_hi = lobe.theta_range
        in_theta = theta >= (theta_lo * _DEG2RAD)
        if theta_hi < 180.0:
            in_theta = in_theta & (theta < (theta_hi * _DEG2RAD))
        else:
            in_theta = in_theta & (theta <= (theta_hi * _DEG2RAD))

        phi_lo, phi_hi = lobe.phi_range
        if (phi_hi - phi_lo) >= 360.0:
            return in_theta

        phi_offset = _wrap_to_two_pi(phi - phi_lo * _DEG2RAD)
        return in_theta & (phi_offset < ((phi_hi - phi_lo) * _DEG2RAD))

#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Scattering model of 3GPP TR 38.901, clause 7.9.2.

Ported from ``sionna/rt/rcs/tr38901/scattering_model.py`` (Sionna RT 2.2.1).
Pure PyTorch implementation with zero Mitsuba or Dr.Jit dependencies.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, List, Sequence, Tuple

import torch

from ..scattering_model import ScatteringModel
from ..scattering_points import _as_points_3d
from .cpm import TR38901CPM
from .parameters import MODEL_2, LobeParameters, get_target_parameters
from .rcs import TR38901RCS

_DEG2RAD = math.pi / 180.0


class TR38901ScatteringModel(ScatteringModel):
    """3GPP TR 38.901 clause 7.9.2 scattering model of a sensing target."""

    def __init__(
        self,
        object_type: str,
        model_type: int = MODEL_2,
        lcs_positions: Any = None,
        random_sigma_s: bool = False,
        random_phases: bool = False,
        random_xpr: bool = False,
    ) -> None:
        parameters = get_target_parameters(object_type, model_type)
        if lcs_positions is None:
            raise ValueError(
                "`lcs_positions` must be provided by a TR38901SensingTarget"
            )
        pos_t = _as_points_3d(lcs_positions)
        if int(pos_t.shape[0]) != parameters.num_scattering_points:
            raise ValueError(
                f"`lcs_positions` must contain {parameters.num_scattering_points} "
                f"point(s) for '{object_type}'"
            )

        self._object_type = object_type
        self._model_type = model_type
        self._parameters = parameters
        self._random_sigma_s = random_sigma_s
        self._random_phases = random_phases
        self._random_xpr = random_xpr

        positions, orientations, rcs, cpm = self._build_scattering_points(pos_t)
        self._rcs = tuple(rcs)
        self._cpm = cpm
        super().__init__(positions, orientations, rcs, cpm)

    @property
    def object_type(self) -> str:
        return self._object_type

    @property
    def model_type(self) -> int:
        return self._model_type

    @property
    def random_sigma_s(self) -> bool:
        return self._random_sigma_s

    @random_sigma_s.setter
    def random_sigma_s(self, value: bool) -> None:
        for rcs in self._rcs:
            rcs.random_sigma_s = value
        self._random_sigma_s = value

    @property
    def random_phases(self) -> bool:
        return self._random_phases

    @random_phases.setter
    def random_phases(self, value: bool) -> None:
        self._cpm.random_phases = value
        self._random_phases = value

    @property
    def random_xpr(self) -> bool:
        return self._random_xpr

    @random_xpr.setter
    def random_xpr(self, value: bool) -> None:
        self._cpm.random_xpr = value
        self._random_xpr = value

    def _build_scattering_points(
        self, positions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, List[TR38901RCS], TR38901CPM]:
        if self._parameters.num_scattering_points == 1:
            orientations = [(0.0, 0.0, 0.0)]
            rcs = [self._make_rcs(self._parameters.lobes)]
        else:
            orientations = []
            rcs = []
            for lobe in self._parameters.lobes:
                if lobe.azimuth_dependent:
                    assert lobe.phi_center is not None
                    orientations.append((lobe.phi_center * _DEG2RAD, 0.0, 0.0))
                    lobe = replace(lobe, phi_center=0.0)
                else:
                    orientations.append((0.0, 0.0, 0.0))
                rcs.append(self._make_rcs([lobe]))

        cpm = TR38901CPM(
            self._parameters.xpr_mean_db,
            xpr_std_db=self._parameters.xpr_std_db,
            random_phases=self._random_phases,
            random_xpr=self._random_xpr,
        )
        ort_t = torch.tensor(orientations, dtype=positions.dtype, device=positions.device)
        return positions, ort_t, rcs, cpm

    def _make_rcs(self, lobes: Sequence[LobeParameters]) -> TR38901RCS:
        return TR38901RCS(
            lobes,
            k1=self._parameters.k1,
            k2=self._parameters.k2,
            sigma_m_db=self._parameters.sigma_m_db,
            sigma_s_std_db=self._parameters.sigma_s_db,
            random_sigma_s=self._random_sigma_s,
        )

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(object_type='{self._object_type}', "
            f"model_type={self._model_type})"
        )

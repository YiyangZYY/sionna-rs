#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Scattering model of a sensing target.

Ported from ``sionna/rt/rcs/scattering_model.py`` (Sionna RT 2.2.1).
Pure PyTorch implementation with zero Mitsuba or Dr.Jit dependencies.
"""

from __future__ import annotations

from typing import Any

from .cpm import CPMCallable
from .rcs import RCSCallable
from .scattering_points import ScatteringPoints


class ScatteringModel:
    r"""Scattering model of a sensing target holding LCS scattering points.

    Parameters
    ----------
    lcs_positions : array-like or torch.Tensor or None, default None
        Positions of the scattering points in the LCS [m], shape ``[N, 3]`` or ``[3]``.
    lcs_orientations : array-like or torch.Tensor or None, default None
        Orientations ``(alpha, beta, gamma)`` [rad] in the LCS. Defaults to zeros.
    rcs : list[str | RCSCallable] | str | RCSCallable | None, default None
        RCS callable(s) or registered name(s).
    cpm : list[str | CPMCallable] | str | CPMCallable | None, default None
        CPM callable(s) or registered name(s).
    """

    def __init__(
        self,
        lcs_positions: Any = None,
        lcs_orientations: Any = None,
        rcs: list[str | RCSCallable] | str | RCSCallable | None = None,
        cpm: list[str | CPMCallable] | str | CPMCallable | None = None,
    ) -> None:
        self._spst = ScatteringPoints()
        if lcs_positions is not None:
            self.add_scattering_points(lcs_positions, lcs_orientations, rcs, cpm)

    @property
    def spst(self) -> ScatteringPoints:
        """Scattering points of the model."""
        return self._spst

    def add_scattering_points(
        self,
        lcs_positions: Any,
        lcs_orientations: Any = None,
        rcs: list[str | RCSCallable] | str | RCSCallable | None = None,
        cpm: list[str | CPMCallable] | str | CPMCallable | None = None,
    ) -> None:
        """Append scattering points to this model."""
        added = ScatteringPoints(lcs_positions, lcs_orientations, rcs, cpm)
        self._spst = self._spst.concat(added)

    def remove_scattering_points(self, indices: int | list[int]) -> None:
        """Remove scattering points at ``indices``."""
        self._spst = self._spst.remove(indices)

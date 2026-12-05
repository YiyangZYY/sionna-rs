#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Classes and methods related to antenna arrays.

Ported from ``sionna/rt/antenna_array.py`` (Sionna RT 2.2.1).
"""

from __future__ import annotations

from numbers import Integral

import torch

from .antenna_pattern import AntennaPattern, antenna_pattern_registry
from .utils.geometry import rotation_matrix
from .utils.misc import _as_float_tensor


class AntennaArray:
    """Class implementing an antenna array.

    :param antenna_pattern: Antenna pattern shared by all array elements.
    :param normalized_positions: Relative antenna positions normalized by wavelength,
        shape ``[array_size, 3]`` (or ``[3]`` for a single element).
    :param dtype: Floating-point dtype (default ``torch.float32``).
    :param device: Target PyTorch device.
    """

    def __init__(
        self,
        antenna_pattern: AntennaPattern,
        normalized_positions: torch.Tensor,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ):
        self._dtype = dtype
        self._device = torch.device(device) if device is not None else None
        self.antenna_pattern = antenna_pattern
        self.normalized_positions = normalized_positions

    @property
    def antenna_pattern(self) -> AntennaPattern:
        """Get/set the antenna pattern."""
        return self._antenna_pattern

    @antenna_pattern.setter
    def antenna_pattern(self, v: AntennaPattern) -> None:
        if not isinstance(v, AntennaPattern):
            raise TypeError(
                "`antenna_pattern` must be an instance of type "
                f"AntennaPattern, found type '{type(v)}'."
            )
        self._antenna_pattern = v

    @property
    def normalized_positions(self) -> torch.Tensor:
        """Relative normalized positions ``[array_size, 3]`` in wavelengths."""
        return self._normalized_positions

    @normalized_positions.setter
    def normalized_positions(self, normalized_positions) -> None:
        pos = _as_float_tensor(
            normalized_positions, dtype=self._dtype, device=self._device
        )
        if pos.ndim == 1:
            if pos.shape[0] != 3:
                raise ValueError("`normalized_positions` must have last dimension 3")
            pos = pos.unsqueeze(0)
        elif pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(
                "`normalized_positions` must have shape [N, 3] or [3], "
                f"got {tuple(pos.shape)}"
            )
        self._normalized_positions = pos

    def positions(
        self,
        wavelength: float | torch.Tensor,
        expand_patterns: bool = False,
    ) -> torch.Tensor:
        """Relative antenna positions in meters, shape ``[array_size, 3]`` (or ``[num_ant, 3]``)."""
        if not isinstance(expand_patterns, bool):
            raise TypeError("`expand_patterns` must be a bool")

        pos = self._normalized_positions
        if expand_patterns:
            num_patterns = len(self.antenna_pattern.patterns)
            pos = pos.repeat(num_patterns, 1)
        return pos * wavelength

    @property
    def num_ant(self) -> int:
        """Number of linearly polarized antennas (dual-pol elements count as 2)."""
        return int(self._normalized_positions.shape[0]) * len(
            self.antenna_pattern.patterns
        )

    @property
    def array_size(self) -> int:
        """Number of physical antenna locations (dual-pol elements count as 1)."""
        return int(self._normalized_positions.shape[0])

    def rotate(
        self,
        wavelength: float | torch.Tensor,
        orientation: torch.Tensor,
    ) -> torch.Tensor:
        """Relative positions scaled by ``wavelength`` and rotated by ``orientation``."""
        p = self.positions(wavelength)
        rot_mat = rotation_matrix(
            _as_float_tensor(orientation, dtype=p.dtype, device=p.device)
        )
        return torch.matmul(p, rot_mat.transpose(-1, -2))

    def rotated_positions(
        self,
        wavelength: float | torch.Tensor,
        orientation: torch.Tensor,
        expand_patterns: bool = False,
    ) -> torch.Tensor:
        """Relative antenna positions scaled by ``wavelength`` and rotated by ``orientation``."""
        p = self.positions(wavelength, expand_patterns=expand_patterns)
        rot_mat = rotation_matrix(
            _as_float_tensor(orientation, dtype=p.dtype, device=p.device)
        )
        return torch.matmul(p, rot_mat.transpose(-1, -2))


class PlanarArray(AntennaArray):
    """Planar antenna array in the y-z plane, numbered column-first top-left to bottom-right."""

    def __init__(
        self,
        num_rows: int,
        num_cols: int,
        vertical_spacing: float = 0.5,
        horizontal_spacing: float = 0.5,
        pattern: str | AntennaPattern = "iso",
        polarization: str = "V",
        polarization_model: str | int = "tr38901_2",
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
        **kwargs,
    ):
        if isinstance(num_rows, bool) or not isinstance(num_rows, Integral):
            raise TypeError("`num_rows` must be an integer")
        if isinstance(num_cols, bool) or not isinstance(num_cols, Integral):
            raise TypeError("`num_cols` must be an integer")
        if num_rows < 1:
            raise ValueError("`num_rows` must be greater than or equal to one")
        if num_cols < 1:
            raise ValueError("`num_cols` must be greater than or equal to one")

        if isinstance(pattern, AntennaPattern):
            antenna_pattern = pattern
        else:
            if pattern not in antenna_pattern_registry:
                raise ValueError(
                    f"Unknown antenna pattern '{pattern}'. "
                    f"Registered: {list(antenna_pattern_registry.keys())}"
                )
            antenna_pattern = antenna_pattern_registry[pattern](
                polarization=polarization,
                polarization_model=polarization_model,
                **kwargs,
            )

        # Column-first ordering (matches Sionna RT 2.2.1 dr.meshgrid(arange(rows), arange(cols)))
        jj, ii = torch.meshgrid(
            torch.arange(num_cols, dtype=dtype, device=device),
            torch.arange(num_rows, dtype=dtype, device=device),
            indexing="ij",
        )
        ii = ii.reshape(-1)
        jj = jj.reshape(-1)

        d_v = float(vertical_spacing)
        d_h = float(horizontal_spacing)
        x = torch.zeros_like(ii)
        y = d_h * jj - (num_cols - 1) * d_h / 2.0
        z = -d_v * ii + (num_rows - 1) * d_v / 2.0
        normalized_positions = torch.stack([x, y, z], dim=-1)

        super().__init__(
            antenna_pattern=antenna_pattern,
            normalized_positions=normalized_positions,
            dtype=dtype,
            device=device,
        )

    def show(self):
        """Visualizes the planar antenna array layout (requires matplotlib)."""
        import matplotlib.pyplot as plt
        from matplotlib.markers import MarkerStyle

        pos = self.normalized_positions.detach().cpu().numpy()
        fig = plt.figure()
        plt.plot(
            pos[:, 1],
            pos[:, 2],
            marker=MarkerStyle("+").get_marker(),
            markeredgecolor="red",
            markerfacecolor="red",
            markersize=10,
            linestyle="None",
            markeredgewidth=1,
        )
        for i in range(self.array_size):
            fig.axes[0].annotate(str(i + 1), (pos[i, 1], pos[i, 2]))
        plt.xlabel(r"y ($\lambda$)")
        plt.ylabel(r"z ($\lambda$)")
        plt.title("Planar Array Layout")
        return fig

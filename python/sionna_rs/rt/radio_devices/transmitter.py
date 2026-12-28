#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Class implementing a transmitter.

Ported from ``sionna/rt/radio_devices/transmitter.py`` (Sionna RT 2.2.1).
"""

from __future__ import annotations

from typing import Tuple

import torch

from ..antenna_array import AntennaArray
from ..constants import DEFAULT_TRANSMITTER_COLOR, DEFAULT_TRANSMIT_POWER_DBM
from ..utils.misc import _as_float_tensor, dbm_to_watt
from .radio_device import RadioDevice


class Transmitter(RadioDevice):
    """Class defining a transmitter."""

    def __init__(
        self,
        name: str,
        position,
        orientation=None,
        look_at=None,
        velocity=None,
        power_dbm: float | torch.Tensor = DEFAULT_TRANSMIT_POWER_DBM,
        color: Tuple[float, float, float] = DEFAULT_TRANSMITTER_COLOR,
        display_radius: float | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
        array: AntennaArray | None = None,
    ):
        super().__init__(
            name=name,
            position=position,
            orientation=orientation,
            look_at=look_at,
            velocity=velocity,
            color=color,
            display_radius=display_radius,
            role="tx",
            dtype=dtype,
            device=device,
        )
        self.power_dbm = power_dbm
        self.array = array

    @property
    def array(self) -> AntennaArray | None:
        """Per-site radio map array, or `None` to use the scene's default."""
        return self._array

    @array.setter
    def array(self, value: AntennaArray | None) -> None:
        if value is not None and not isinstance(value, AntennaArray):
            raise TypeError("array must be an AntennaArray or None")
        self._array = value

    @property
    def power_dbm(self) -> torch.Tensor:
        """Get/set transmit power [dBm]."""
        return self._power_dbm

    @power_dbm.setter
    def power_dbm(self, value) -> None:
        self._power_dbm = _as_float_tensor(
            value, dtype=self._dtype, device=self._device
        )

    @property
    def power(self) -> torch.Tensor:
        """Transmit power [W]."""
        return dbm_to_watt(self._power_dbm)

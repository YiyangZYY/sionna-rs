#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Class implementing a generic radio device (transmitter or receiver).

Ported from ``sionna/rt/radio_devices/radio_device.py`` (Sionna RT 2.2.1).
"""

from __future__ import annotations

from typing import Tuple

import torch

from ..utils.geometry import look_at_orientation
from ..utils.misc import _as_float_tensor


class RadioDevice:
    """Generic radio device with position, orientation, velocity, and role."""

    def __init__(
        self,
        name: str,
        position,
        orientation=None,
        look_at=None,
        velocity=None,
        color: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        display_radius: float | None = None,
        role: str | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ):
        self._dtype = dtype
        self._device = torch.device(device) if device is not None else None
        self._name = name
        self._role = role
        self.position = position
        self.color = color
        self.display_radius = display_radius

        if (orientation is not None) and (look_at is not None):
            raise ValueError(
                "Only one of `orientation` or `look_at` can be specified."
            )
        if look_at is None:
            self.orientation = (
                orientation
                if orientation is not None
                else torch.zeros(3, dtype=self._dtype, device=self._device)
            )
        else:
            self.look_at(look_at)

        if velocity is None:
            self.velocity = torch.zeros(3, dtype=self._dtype, device=self._device)
        else:
            self.velocity = velocity

    def _to_vec3(self, v) -> torch.Tensor:
        t = _as_float_tensor(v, dtype=self._dtype, device=self._device)
        if t.ndim == 0:
            t = t.repeat(3)
        elif t.shape != (3,):
            t = t.reshape(3)
        return t

    @property
    def name(self) -> str:
        """Device name."""
        return self._name

    @property
    def role(self) -> str | None:
        """Device role (``'tx'``, ``'rx'``, or ``None``)."""
        return self._role

    @property
    def position(self) -> torch.Tensor:
        """Device position ``(x, y, z)`` [m], shape ``[3]``."""
        return self._position

    @position.setter
    def position(self, v) -> None:
        self._position = self._to_vec3(v)

    @property
    def orientation(self) -> torch.Tensor:
        """Device orientation ``(alpha, beta, gamma)`` [rad], shape ``[3]``."""
        return self._orientation

    @orientation.setter
    def orientation(self, v) -> None:
        self._orientation = self._to_vec3(v)

    @property
    def velocity(self) -> torch.Tensor:
        """Device velocity ``(vx, vy, vz)`` [m/s], shape ``[3]``."""
        return self._velocity

    @velocity.setter
    def velocity(self, v) -> None:
        self._velocity = self._to_vec3(v)

    def look_at(self, target) -> None:
        """Orients the device so its local +x axis points toward ``target``."""
        if hasattr(target, "position"):
            target_pos = target.position
        else:
            target_pos = self._to_vec3(target)
        self.orientation = look_at_orientation(
            self.position, target_pos, "radio device"
        )

    @property
    def color(self) -> Tuple[float, float, float]:
        """RGB display color in ``[0, 1]``."""
        return self._color

    @color.setter
    def color(self, new_color) -> None:
        if len(new_color) != 3:
            raise ValueError(
                "Color must be a tuple of three RGB components in the range [0, 1]"
            )
        if min(new_color) < 0.0 or max(new_color) > 1.0:
            raise ValueError("Color components must be in the range [0, 1]")
        self._color = (float(new_color[0]), float(new_color[1]), float(new_color[2]))

    @property
    def display_radius(self) -> float | None:
        """Display sphere radius [m], or None for automatic heuristic."""
        return self._display_radius

    @display_radius.setter
    def display_radius(self, radius: float | None) -> None:
        if (radius is not None) and (radius < 0):
            raise ValueError("The display radius must be a float >= 0 or None.")
        self._display_radius = radius

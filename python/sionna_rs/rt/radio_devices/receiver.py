#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Class implementing a receiver.

Ported from ``sionna/rt/radio_devices/receiver.py`` (Sionna RT 2.2.1).
"""

from __future__ import annotations

from typing import Tuple

import torch

from ..constants import DEFAULT_RECEIVER_COLOR
from .radio_device import RadioDevice


class Receiver(RadioDevice):
    """Class defining a receiver."""

    def __init__(
        self,
        name: str,
        position,
        orientation=None,
        look_at=None,
        velocity=None,
        color: Tuple[float, float, float] = DEFAULT_RECEIVER_COLOR,
        display_radius: float | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ):
        super().__init__(
            name=name,
            position=position,
            orientation=orientation,
            look_at=look_at,
            velocity=velocity,
            color=color,
            display_radius=display_radius,
            role="rx",
            dtype=dtype,
            device=device,
        )

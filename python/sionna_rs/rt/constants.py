#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Constants of Sionna RT.

Ported from ``sionna/rt/constants.py`` (Sionna RT 2.2.1).
"""

import math
import numpy as np
from scipy.constants import (
    c as SPEED_OF_LIGHT,
    epsilon_0 as VACUUM_PERMITTIVITY,
    mu_0 as VACUUM_PERMEABILITY,
)

#: Mathematical constant pi
PI = math.pi

#: Impedance of free space [Ohm]
FREESPACE_IMPEDANCE = math.sqrt(VACUUM_PERMEABILITY / VACUUM_PERMITTIVITY)


class InteractionType:
    """Constants representing the type of interaction."""

    #: No interaction
    NONE = 0

    #: Specular reflection
    SPECULAR = 1 << 0  # 1

    #: Diffuse reflection
    DIFFUSE = 1 << 1  # 2

    #: Refraction
    REFRACTION = 1 << 2  # 4

    #: Diffraction
    DIFFRACTION = 1 << 3  # 8

    #: Sensing
    SENSING = 1 << 4  # 16


#: Default frequency [Hz]
DEFAULT_FREQUENCY = 3.5e9

#: Default bandwidth [Hz]
DEFAULT_BANDWIDTH = 1e6  # Hz

#: Default temperature [K]
DEFAULT_TEMPERATURE = 293

#: Default transmit power [dBm]
DEFAULT_TRANSMIT_POWER_DBM = 44

#: Default background color for the preview
DEFAULT_PREVIEW_BACKGROUND_COLOR = "white"

#: Default color used to visualize transmitters in preview and rendering (R,G,B)
DEFAULT_TRANSMITTER_COLOR = (1.0, 0.0, 0.0)
#: Default color used to visualize receivers in preview and rendering (R,G,B)
DEFAULT_RECEIVER_COLOR = (0.4, 0.8, 0.4)
#: Default color used to visualize picked points in preview (R,G,B)
DEFAULT_PICKER_COLOR = (0.99, 0.73, 0.01)
#: Default color used to visualize sensing targets in preview and rendering (R,G,B)
DEFAULT_SENSING_TARGET_COLOR = (0.2, 0.4, 1.0)
#: Default opacity used to visualize sensing targets in preview and rendering
DEFAULT_SENSING_TARGET_OPACITY = 0.5

#: Color used to visualize line-of-sight path segments (R,G,B)
LOS_COLOR = (0.5, 0.5, 0.5)
#: Color used to visualize specularly reflected path segments (R,G,B)
SPECULAR_COLOR = (0.6, 0.6, 1.0)
#: Color used to visualize diffusely reflected path segments (R,G,B)
DIFFUSE_COLOR = (0.6, 1.0, 0.6)
#: Color used to visualize transmitted path segments (R,G,B)
REFRACTION_COLOR = (1.0, 0.6, 0.6)
#: Color used to visualize diffracted path segments (R,G,B)
DIFFRACTION_COLOR = (0.6, 0.0, 0.6)
#: Color used to visualize sensing path segments (R,G,B)
SENSING_COLOR = (1.0, 0.8, 0.2)

#: Maps interaction type to color
INTERACTION_TYPE_TO_COLOR = {
    None: LOS_COLOR,
    InteractionType.SPECULAR: SPECULAR_COLOR,
    InteractionType.DIFFUSE: DIFFUSE_COLOR,
    InteractionType.REFRACTION: REFRACTION_COLOR,
    InteractionType.DIFFRACTION: DIFFRACTION_COLOR,
    InteractionType.SENSING: SENSING_COLOR,
}

#: Flag used to indicate to the radio material that the Jones matrix is not needed
NO_JONES_MATRIX = 1 << 10

#: Constant representing the default thickness of radio materials [m]
DEFAULT_THICKNESS = 0.1

#: Constant representing an invalid shape
INVALID_SHAPE = np.uint32(0xFFFFFFFF)
#: Constant representing an invalid primitive
INVALID_PRIMITIVE = np.uint32(0xFFFFFFFF)

#: Numerical stability constant (matches Dr.Jit ``dr.epsilon(mi.Float) * 100.`` = 2^-24 * 100)
EPSILON_FLOAT = 0.5 * float(np.finfo(np.float32).eps) * 100.0

#: Minimum length of a path segment [m]
MIN_SEGMENT_LENGTH = 1e-2

#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Radar Cross-Section (RCS) and ISAC sensing models for Sionna RT.

Ported from ``sionna/rt/rcs/__init__.py`` (Sionna RT 2.2.1).
"""

from .constant_rcs_sensing_target import ConstantRCSSensingTarget
from .cpm import (
    ConstantCPM,
    CPMCallable,
    cpm_registry,
    get_cpm,
    register_cpm,
    unregister_cpm,
)
from .rcs import (
    ConstantRCS,
    RCSCallable,
    get_rcs,
    rcs_registry,
    register_rcs,
    unregister_rcs,
)
from .scattering_model import ScatteringModel
from .scattering_points import ScatteringPoints
from .sensing_target import SensingTarget
from .solver import RCSSolver
from . import tr38901
from .tr38901 import (
    TR38901CPM,
    TR38901RCS,
    TR38901ScatteringModel,
    TR38901SensingTarget,
)

__all__ = [
    "RCSCallable",
    "rcs_registry",
    "register_rcs",
    "unregister_rcs",
    "get_rcs",
    "ConstantRCS",
    "CPMCallable",
    "cpm_registry",
    "register_cpm",
    "unregister_cpm",
    "get_cpm",
    "ConstantCPM",
    "ScatteringPoints",
    "ScatteringModel",
    "SensingTarget",
    "ConstantRCSSensingTarget",
    "RCSSolver",
    "tr38901",
    "TR38901RCS",
    "TR38901CPM",
    "TR38901ScatteringModel",
    "TR38901SensingTarget",
]

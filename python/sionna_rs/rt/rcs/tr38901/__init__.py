#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""3GPP TR 38.901 clause 7.9.2 sensing target models."""

from .cpm import TR38901CPM
from .parameters import (
    MODEL_1,
    MODEL_2,
    OBJECT_TYPES,
    TARGET_PARAMETERS,
    LobeParameters,
    TargetParameters,
    get_target_parameters,
)
from .rcs import TR38901RCS
from .scattering_model import TR38901ScatteringModel
from .sensing_target import TR38901SensingTarget

__all__ = [
    "MODEL_1",
    "MODEL_2",
    "OBJECT_TYPES",
    "TARGET_PARAMETERS",
    "LobeParameters",
    "TargetParameters",
    "get_target_parameters",
    "TR38901RCS",
    "TR38901CPM",
    "TR38901ScatteringModel",
    "TR38901SensingTarget",
]

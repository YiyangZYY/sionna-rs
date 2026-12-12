#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Parameters of the RCS models of 3GPP TR 38.901, clause 7.9.2.

Ported from ``sionna/rt/rcs/tr38901/parameters.py`` (Sionna RT 2.2.1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

MODEL_1 = 1
MODEL_2 = 2


@dataclass(frozen=True)
class LobeParameters:
    """One set of parameters of a scattering point (Tables 7.9.2.1-2 to 7.9.2.1-7)."""

    name: str
    phi_center: float | None
    phi_3db: float | None
    theta_center: float
    theta_3db: float
    g_max: float
    sigma_max: float
    theta_range: Tuple[float, float]
    phi_range: Tuple[float, float]

    @property
    def azimuth_dependent(self) -> bool:
        return self.phi_center is not None

    @property
    def floor(self) -> float:
        return self.g_max - self.sigma_max


@dataclass(frozen=True)
class TargetParameters:
    """Parameters of the RCS and CPM of one type of sensing target."""

    lobes: Tuple[LobeParameters, ...]
    num_scattering_points: int
    k1: float
    k2: float
    sigma_m_db: float
    sigma_s_db: float
    xpr_mean_db: float
    xpr_std_db: float
    dimensions: Tuple[float, float, float]


# XPR of Table 7.9.2.2-1, as (mean, standard deviation) [dB]
_XPR_UAV = (13.75, 7.07)
_XPR_HUMAN = (19.81, 4.25)
_XPR_VEHICLE = (21.12, 6.88)
_XPR_AGV = (9.60, 6.85)

# Default sizes (length, width, height) [m]
_SIZE_UAV_SMALL = (0.3, 0.4, 0.2)
_SIZE_UAV_LARGE = (1.6, 1.5, 0.7)
_SIZE_HUMAN = (0.5, 0.5, 1.75)
_SIZE_AGV = (0.5, 1.0, 0.5)
_SIZE_VEHICLE = (5.0, 2.0, 1.6)

# Table 7.9.2.1-1
_TABLE_1_UAV_SMALL = (-12.81, 3.74)
_TABLE_1_HUMAN = (-1.37, 3.94)

# Table 7.9.2.1-2: UAV with large size
_TABLE_2 = (
    LobeParameters("left", 90.0, 7.13, 90.0, 8.68, 7.43, 14.30, (45.0, 135.0), (45.0, 135.0)),
    LobeParameters("back", 180.0, 10.09, 90.0, 11.43, 3.99, 10.86, (45.0, 135.0), (135.0, 225.0)),
    LobeParameters("right", 270.0, 7.13, 90.0, 8.68, 7.43, 14.30, (45.0, 135.0), (225.0, 315.0)),
    LobeParameters("front", 0.0, 14.19, 90.0, 16.53, 1.02, 7.89, (45.0, 135.0), (-45.0, 45.0)),
    LobeParameters("bottom", None, None, 180.0, 4.93, 13.55, 20.42, (135.0, 180.0), (0.0, 360.0)),
    LobeParameters("roof", None, None, 0.0, 4.93, 13.55, 20.42, (0.0, 45.0), (0.0, 360.0)),
)

# Table 7.9.2.1-3: human with RCS model 2
_TABLE_3 = (
    LobeParameters("front", 0.0, 216.65, 90.0, 55.7, 2.14, 7.7, (0.0, 180.0), (-90.0, 90.0)),
    LobeParameters("back", 180.0, 216.65, 90.0, 55.7, 2.14, 7.7, (0.0, 180.0), (90.0, 270.0)),
)

# Table 7.9.2.1-4: vehicle with single scattering point
_TABLE_4 = (
    LobeParameters("left", 90.0, 26.90, 79.70, 44.42, 20.75, 13.68, (30.0, 180.0), (45.0, 135.0)),
    LobeParameters("back", 180.0, 36.32, 79.65, 36.73, 14.56, 7.50, (30.0, 180.0), (135.0, 225.0)),
    LobeParameters("right", 270.0, 26.90, 79.70, 44.42, 20.75, 13.68, (30.0, 180.0), (225.0, 315.0)),
    LobeParameters("front", 0.0, 40.54, 71.75, 29.13, 15.52, 8.45, (30.0, 180.0), (-45.0, 45.0)),
    LobeParameters("roof", None, None, 0.00, 18.13, 21.26, 14.19, (0.0, 30.0), (0.0, 360.0)),
)

# Table 7.9.2.1-5: vehicle with multiple scattering points
_TABLE_5 = (
    LobeParameters("left", 90.0, 26.90, 79.70, 44.42, 20.60, 20.52, (0.0, 180.0), (0.0, 360.0)),
    LobeParameters("back", 180.0, 36.32, 79.65, 36.73, 13.90, 13.82, (0.0, 180.0), (0.0, 360.0)),
    LobeParameters("right", 270.0, 26.90, 79.70, 44.42, 20.60, 20.52, (0.0, 180.0), (0.0, 360.0)),
    LobeParameters("front", 0.0, 40.54, 71.75, 29.13, 14.99, 14.91, (0.0, 180.0), (0.0, 360.0)),
    LobeParameters("roof", None, None, 0.00, 18.13, 21.12, 21.05, (0.0, 180.0), (0.0, 360.0)),
)

# Table 7.9.2.1-6: AGV with single scattering point
_TABLE_6 = (
    LobeParameters("front", 0.0, 13.68, 90.0, 13.68, 13.02, 23.29, (30.0, 180.0), (-45.0, 45.0)),
    LobeParameters("left", 90.0, 15.53, 75.0, 20.03, 7.33, 17.60, (30.0, 180.0), (45.0, 135.0)),
    LobeParameters("back", 180.0, 12.49, 90.0, 11.89, 11.01, 21.28, (30.0, 180.0), (135.0, 225.0)),
    LobeParameters("right", 270.0, 15.53, 75.0, 20.03, 7.33, 17.60, (30.0, 180.0), (225.0, 315.0)),
    LobeParameters("roof", None, None, 0.0, 11.44, 11.79, 22.06, (0.0, 30.0), (0.0, 360.0)),
)

# Table 7.9.2.1-7: AGV with multiple scattering points
_TABLE_7 = (
    LobeParameters("front", 0.0, 13.68, 90.0, 13.68, 13.00, 30.26, (0.0, 180.0), (0.0, 360.0)),
    LobeParameters("left", 90.0, 15.53, 75.0, 20.03, 7.27, 24.53, (0.0, 180.0), (0.0, 360.0)),
    LobeParameters("back", 180.0, 12.49, 90.0, 11.89, 10.98, 28.24, (0.0, 180.0), (0.0, 360.0)),
    LobeParameters("right", 270.0, 15.53, 75.0, 20.03, 7.27, 24.53, (0.0, 180.0), (0.0, 360.0)),
    LobeParameters("roof", None, None, 0.0, 11.44, 11.77, 29.03, (0.0, 180.0), (0.0, 360.0)),
)

TARGET_PARAMETERS = {
    ("uav-small-size", MODEL_1): TargetParameters(
        lobes=(), num_scattering_points=1, k1=0.0, k2=0.0,
        sigma_m_db=_TABLE_1_UAV_SMALL[0], sigma_s_db=_TABLE_1_UAV_SMALL[1],
        xpr_mean_db=_XPR_UAV[0], xpr_std_db=_XPR_UAV[1],
        dimensions=_SIZE_UAV_SMALL,
    ),
    ("human", MODEL_1): TargetParameters(
        lobes=(), num_scattering_points=1, k1=0.0, k2=0.0,
        sigma_m_db=_TABLE_1_HUMAN[0], sigma_s_db=_TABLE_1_HUMAN[1],
        xpr_mean_db=_XPR_HUMAN[0], xpr_std_db=_XPR_HUMAN[1],
        dimensions=_SIZE_HUMAN,
    ),
    ("uav-large-size", MODEL_2): TargetParameters(
        lobes=_TABLE_2, num_scattering_points=1, k1=6.05, k2=1.33,
        sigma_m_db=-5.85, sigma_s_db=2.50,
        xpr_mean_db=_XPR_UAV[0], xpr_std_db=_XPR_UAV[1],
        dimensions=_SIZE_UAV_LARGE,
    ),
    ("human", MODEL_2): TargetParameters(
        lobes=_TABLE_3, num_scattering_points=1, k1=0.5714, k2=0.1,
        sigma_m_db=-1.37, sigma_s_db=3.94,
        xpr_mean_db=_XPR_HUMAN[0], xpr_std_db=_XPR_HUMAN[1],
        dimensions=_SIZE_HUMAN,
    ),
    ("vehicle-single-sp", MODEL_2): TargetParameters(
        lobes=_TABLE_4, num_scattering_points=1, k1=6.0, k2=1.65,
        sigma_m_db=11.25, sigma_s_db=3.41,
        xpr_mean_db=_XPR_VEHICLE[0], xpr_std_db=_XPR_VEHICLE[1],
        dimensions=_SIZE_VEHICLE,
    ),
    ("vehicle-multi-sp", MODEL_2): TargetParameters(
        lobes=_TABLE_5, num_scattering_points=5, k1=6.0, k2=1.65,
        sigma_m_db=11.25, sigma_s_db=3.41,
        xpr_mean_db=_XPR_VEHICLE[0], xpr_std_db=_XPR_VEHICLE[1],
        dimensions=_SIZE_VEHICLE,
    ),
    ("agv-single-sp", MODEL_2): TargetParameters(
        lobes=_TABLE_6, num_scattering_points=1, k1=12.0, k2=1.45,
        sigma_m_db=-4.25, sigma_s_db=2.51,
        xpr_mean_db=_XPR_AGV[0], xpr_std_db=_XPR_AGV[1],
        dimensions=_SIZE_AGV,
    ),
    ("agv-multi-sp", MODEL_2): TargetParameters(
        lobes=_TABLE_7, num_scattering_points=5, k1=12.0, k2=1.45,
        sigma_m_db=-4.25, sigma_s_db=2.51,
        xpr_mean_db=_XPR_AGV[0], xpr_std_db=_XPR_AGV[1],
        dimensions=_SIZE_AGV,
    ),
}

OBJECT_TYPES = (
    "uav-small-size",
    "uav-large-size",
    "human",
    "vehicle-single-sp",
    "vehicle-multi-sp",
    "agv-single-sp",
    "agv-multi-sp",
)

_AMBIGUOUS_OBJECT_TYPES = ("vehicle", "agv")


def get_target_parameters(object_type: str, model_type: int) -> TargetParameters:
    """Return the 3GPP TR 38.901 target parameters for ``(object_type, model_type)``."""
    if object_type in _AMBIGUOUS_OBJECT_TYPES:
        raise ValueError(
            f"The specifications provide both a single and a multiple "
            f"scattering point model for '{object_type}', so one of "
            f"'{object_type}-single-sp' and '{object_type}-multi-sp' must be selected."
        )
    if object_type not in OBJECT_TYPES:
        raise ValueError(
            f"Unknown object type '{object_type}'. Must be one of {list(OBJECT_TYPES)}"
        )
    if model_type not in (MODEL_1, MODEL_2):
        raise ValueError(
            f"Invalid model type '{model_type}'. Must be either {MODEL_1} or {MODEL_2}"
        )
    parameters = TARGET_PARAMETERS.get((object_type, model_type))
    if parameters is None:
        available = sorted(
            model for ot, model in TARGET_PARAMETERS if ot == object_type
        )
        raise ValueError(
            f"The specifications do not define RCS model {model_type} for "
            f"'{object_type}'. Available model types for this object type: {available}"
        )
    return parameters

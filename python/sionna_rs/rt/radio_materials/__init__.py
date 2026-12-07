#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Radio materials and scattering patterns for Sionna-RS RT."""

from .absorber_material import AbsorberMaterial, AbsorberRadioMaterial
from .itu import ITU_MATERIALS_PROPERTIES, itu_material, itu_material_properties
from .itu_material import ITURadioMaterial
from .radio_material import (
    DEFAULT_FREQUENCY,
    DEFAULT_THICKNESS,
    RadioMaterial,
    complex_relative_permittivity,
    fresnel_reflection_coefficients_simplified,
    itu_coefficients_single_layer_slab,
    jones_matrix_to_world_implicit,
)
from .radio_material_base import RadioMaterialBase
from .scattering_pattern import (
    BackscatteringPattern,
    DirectivePattern,
    LambertianPattern,
    ScatteringPattern,
    register_scattering_pattern,
    scattering_pattern_registry,
)

__all__ = [
    "AbsorberMaterial",
    "AbsorberRadioMaterial",
    "BackscatteringPattern",
    "DEFAULT_FREQUENCY",
    "DEFAULT_THICKNESS",
    "DirectivePattern",
    "ITU_MATERIALS_PROPERTIES",
    "ITURadioMaterial",
    "LambertianPattern",
    "RadioMaterial",
    "RadioMaterialBase",
    "ScatteringPattern",
    "complex_relative_permittivity",
    "fresnel_reflection_coefficients_simplified",
    "itu_coefficients_single_layer_slab",
    "itu_material",
    "itu_material_properties",
    "jones_matrix_to_world_implicit",
    "register_scattering_pattern",
    "scattering_pattern_registry",
]

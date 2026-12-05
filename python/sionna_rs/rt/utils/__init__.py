#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Utility module of Sionna RT.

Ported from ``sionna/rt/utils/__init__.py`` (Sionna RT 2.2.1).
"""

from .electromagnetics import (
    complex_relative_permittivity,
    cot_times_f_utd,
    f_utd,
    fresnel,
    fresnel_integral,
    fresnel_reflection_coefficients_simplified,
    fresnel_sin_cos_angles,
    fresnel_transmission_coefficients_simplified,
    itu_coefficients_single_layer_slab,
    itu_coefficients_thin_sheet,
)
from .fibonacci import (
    fibonacci_lattice,
    fibonacci_lattice_2d,
    square_to_uniform_sphere,
)
from .geometry import (
    angles_to_unit_vec,
    component_transform,
    concat_points,
    cross,
    dot,
    look_at_orientation,
    normalize,
    phi_hat,
    point_plane_reflection,
    project_onto_plane,
    r_hat,
    reflection_direction,
    rotate,
    rotate_vector_around_axis,
    rotation_matrix,
    theta_hat,
    theta_phi_from_unit_vec,
    vector_plane_reflection,
)
from .hashing import (
    EdgeHasher,
    GeometricElementHasher,
    PlaneHasher,
    hash_fnv1a,
    hash_path,
)
from .jones import (
    implicit_basis_vector,
    jones_matrix_from_real_imag,
    jones_matrix_rotator,
    jones_matrix_rotator_flip_forward,
    jones_matrix_to_world_implicit,
    jones_to_world,
    jones_vec_dot,
    rotation_between_bases,
    to_world_jones_rotator,
    transverse_basis_from_normal,
    world_to_jones,
)
from .meshes import load_mesh, transform_mesh
from .misc import (
    complex_sqrt,
    cot,
    cpx_mul,
    dbm_to_watt,
    isclose,
    log10,
    map_angle_to_canonical_range,
    safe_atan2,
    sigmoid,
    sinc,
    subcarrier_frequencies,
    watt_to_dbm,
)

__all__ = [
    # geometry
    "angles_to_unit_vec",
    "component_transform",
    "concat_points",
    "cross",
    "dot",
    "look_at_orientation",
    "normalize",
    "phi_hat",
    "point_plane_reflection",
    "project_onto_plane",
    "r_hat",
    "reflection_direction",
    "rotate",
    "rotate_vector_around_axis",
    "rotation_matrix",
    "theta_hat",
    "theta_phi_from_unit_vec",
    "vector_plane_reflection",
    # electromagnetics
    "complex_relative_permittivity",
    "cot_times_f_utd",
    "f_utd",
    "fresnel",
    "fresnel_integral",
    "fresnel_reflection_coefficients_simplified",
    "fresnel_sin_cos_angles",
    "fresnel_transmission_coefficients_simplified",
    "itu_coefficients_single_layer_slab",
    "itu_coefficients_thin_sheet",
    # jones
    "implicit_basis_vector",
    "jones_matrix_from_real_imag",
    "jones_matrix_rotator",
    "jones_matrix_rotator_flip_forward",
    "jones_matrix_to_world_implicit",
    "jones_to_world",
    "jones_vec_dot",
    "rotation_between_bases",
    "to_world_jones_rotator",
    "transverse_basis_from_normal",
    "world_to_jones",
    # fibonacci
    "fibonacci_lattice",
    "fibonacci_lattice_2d",
    "square_to_uniform_sphere",
    # hashing
    "EdgeHasher",
    "GeometricElementHasher",
    "PlaneHasher",
    "hash_fnv1a",
    "hash_path",
    # meshes
    "load_mesh",
    "transform_mesh",
    # misc
    "complex_sqrt",
    "cot",
    "cpx_mul",
    "dbm_to_watt",
    "isclose",
    "log10",
    "map_angle_to_canonical_range",
    "safe_atan2",
    "sigmoid",
    "sinc",
    "subcarrier_frequencies",
    "watt_to_dbm",
]

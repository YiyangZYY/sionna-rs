#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Built-in scene path registry for Sionna-RS RT.

Ported from ``sionna/rt/scenes/__init__.py`` and scene path constants in
``sionna/rt/scene.py`` (Sionna RT 2.2.1).
"""

from __future__ import annotations

import os

_SCENES_DIR = os.path.dirname(os.path.abspath(__file__))

#: Sentinel value representing an empty scene (no geometry)
empty: str = "__empty__"

#: Example scene containing a metallic box
box: str = os.path.join(_SCENES_DIR, "box", "box.xml")

#: Example scene containing a metallic box and a knife made of glass
box_knife: str = os.path.join(_SCENES_DIR, "box_knife", "box_knife.xml")

#: Example scene containing a metallic box and one screen made of glass
box_one_screen: str = os.path.join(
    _SCENES_DIR, "box_one_screen", "box_one_screen.xml"
)

#: Example scene containing a metallic box and two screens made of glass
box_two_screens: str = os.path.join(
    _SCENES_DIR, "box_two_screens", "box_two_screens.xml"
)

#: Example scene containing two metallic squares
double_reflector: str = os.path.join(
    _SCENES_DIR, "double_reflector", "double_reflector.xml"
)

#: Example scene containing a ground plane and a vertical wall
floor_wall: str = os.path.join(_SCENES_DIR, "floor_wall", "floor_wall.xml")

#: Example scene containing a metallic reflector
simple_reflector: str = os.path.join(
    _SCENES_DIR, "simple_reflector", "simple_reflector.xml"
)

#: Example scene containing a few rectangular building blocks and a ground plane
simple_street_canyon: str = os.path.join(
    _SCENES_DIR, "simple_street_canyon", "simple_street_canyon.xml"
)

#: Example scene containing rectangular buildings, ground plane, and cars
simple_street_canyon_with_cars: str = os.path.join(
    _SCENES_DIR,
    "simple_street_canyon_with_cars",
    "simple_street_canyon_with_cars.xml",
)

#: Example scene containing a wedge with a 90-degree opening angle
simple_wedge: str = os.path.join(_SCENES_DIR, "simple_wedge", "simple_wedge.xml")

#: Example scene containing three metallic rectangles
triple_reflector: str = os.path.join(
    _SCENES_DIR, "triple_reflector", "triple_reflector.xml"
)

#: Simple mesh of a car (.ply)
low_poly_car: str = os.path.join(_SCENES_DIR, "low_poly_car.ply")

#: Mesh of a sphere (.ply)
sphere: str = os.path.join(_SCENES_DIR, "sphere.ply")

__all__ = [
    "empty",
    "box",
    "box_knife",
    "box_one_screen",
    "box_two_screens",
    "double_reflector",
    "floor_wall",
    "simple_reflector",
    "simple_street_canyon",
    "simple_street_canyon_with_cars",
    "simple_wedge",
    "triple_reflector",
    "low_poly_car",
    "sphere",
]

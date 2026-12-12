#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Sensing target scene object.

Ported from ``sionna/rt/rcs/sensing_target.py`` (Sionna RT 2.2.1).
Pure PyTorch implementation with zero Mitsuba or Dr.Jit dependencies.
"""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np
import torch

from sionna_rs.rt.constants import (
    DEFAULT_SENSING_TARGET_COLOR,
    DEFAULT_SENSING_TARGET_OPACITY,
)
from sionna_rs.rt.radio_materials import AbsorberRadioMaterial, RadioMaterialBase
from sionna_rs.rt.scene_object import SceneObject

from .scattering_model import ScatteringModel


def _make_cuboid_mesh(
    length: float, width: float, height: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Build an axis-aligned cuboid centered at the origin with 8 vertices and 12 faces."""
    hx = 0.5 * float(length)
    hy = 0.5 * float(width)
    hz = 0.5 * float(height)
    vertices = np.array(
        [
            [-hx, -hy, -hz],
            [+hx, -hy, -hz],
            [+hx, +hy, -hz],
            [-hx, +hy, -hz],
            [-hx, -hy, +hz],
            [+hx, -hy, +hz],
            [+hx, +hy, +hz],
            [-hx, +hy, +hz],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -z
            [4, 5, 6], [4, 6, 7],  # +z
            [0, 1, 5], [0, 5, 4],  # -y
            [2, 3, 7], [2, 7, 6],  # +y
            [0, 4, 7], [0, 7, 3],  # -x
            [1, 2, 6], [1, 6, 5],  # +x
        ],
        dtype=np.int32,
    )
    return vertices, faces


class SensingTarget(SceneObject):
    r"""Scene object whose scattering response is described by a :class:`ScatteringModel`.

    Its surface radio material is always an :class:`AbsorberRadioMaterial` so
    that the target casts a radio shadow without generating surface reflections.
    """

    def __init__(
        self,
        name: str,
        scattering_model: ScatteringModel,
        vertices: torch.Tensor | np.ndarray | None = None,
        faces: torch.Tensor | np.ndarray | None = None,
        fname: str | None = None,
        length: float | None = None,
        width: float | None = None,
        height: float | None = None,
        color: Tuple[float, float, float] = DEFAULT_SENSING_TARGET_COLOR,
        display_opacity: float = DEFAULT_SENSING_TARGET_OPACITY,
        position: Any = None,
        orientation: Any = None,
        look_at: Any = None,
        velocity: Any = None,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        if not isinstance(scattering_model, ScatteringModel):
            raise ValueError("`scattering_model` must be a ScatteringModel instance")

        dimensions = (length, width, height)
        has_mesh = (vertices is not None) or (faces is not None)
        cuboid = any(d is not None for d in dimensions)
        num_shapes = int(has_mesh) + int(fname is not None) + int(cuboid)
        if num_shapes != 1:
            raise ValueError(
                "Exactly one of (`vertices`, `faces`), a filename (`fname`), "
                "or cuboid dimensions (`length`, `width`, `height`) must be provided"
            )

        if cuboid:
            if any(d is None for d in dimensions):
                raise ValueError("`length`, `width`, and `height` must all be provided")
            if any(float(d) <= 0.0 for d in dimensions):
                raise ValueError("`length`, `width`, and `height` must be positive")
            vertices, faces = _make_cuboid_mesh(
                float(length), float(width), float(height)  # type: ignore[arg-type]
            )

        radio_material = AbsorberRadioMaterial(name=f"{name}-material", color=color)

        super().__init__(
            name=name,
            vertices=vertices,
            faces=faces,
            fname=fname,
            radio_material=radio_material,
            position=position,
            orientation=orientation,
            look_at=look_at,
            velocity=velocity,
            dtype=dtype,
            device=device,
        )

        self._scattering_model = scattering_model
        self._display_opacity: float = DEFAULT_SENSING_TARGET_OPACITY
        self.display_opacity = display_opacity

    @property
    def display_opacity(self) -> float:
        """Opacity in ``[0, 1]`` for visualization."""
        return self._display_opacity

    @display_opacity.setter
    def display_opacity(self, opacity: float) -> None:
        if (opacity < 0.0) or (opacity > 1.0):
            raise ValueError("The display opacity must be in the range [0, 1]")
        self._display_opacity = float(opacity)

    @property
    def scattering_model(self) -> ScatteringModel:
        """Scattering model of the sensing target."""
        return self._scattering_model

    @property
    def radio_material(self) -> AbsorberRadioMaterial:
        """Read-only absorber radio material of the sensing target."""
        return SceneObject.radio_material.fget(self)  # type: ignore[return-value]

    @radio_material.setter
    def radio_material(self, mat: str | RadioMaterialBase) -> None:
        del mat
        raise ValueError(
            "The radio material of a sensing target absorbs all incident energy "
            "and cannot be changed"
        )

    def clone(self, name: str | None = None) -> SensingTarget:
        """Create a clone of this sensing target sharing its scattering model."""
        clone_name = name if name is not None else f"{self.name}-clone"
        cloned = SensingTarget(
            name=clone_name,
            scattering_model=self.scattering_model,
            vertices=self.vertices.clone(),
            faces=self.faces.clone(),
            color=self.radio_material.color,
            display_opacity=self.display_opacity,
            position=self.position.clone(),
            orientation=self.orientation.clone(),
            velocity=self.velocity.clone(),
            dtype=self.dtype,
            device=self.device,
        )
        cloned.scaling = self.scaling.clone()
        return cloned

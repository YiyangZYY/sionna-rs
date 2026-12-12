#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Sensing targets following 3GPP TR 38.901, clause 7.9.2.

Ported from ``sionna/rt/rcs/tr38901/sensing_target.py`` (Sionna RT 2.2.1).
Pure PyTorch implementation with zero Mitsuba or Dr.Jit dependencies.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch

from sionna_rs.rt.constants import (
    DEFAULT_SENSING_TARGET_COLOR,
    DEFAULT_SENSING_TARGET_OPACITY,
)
from sionna_rs.rt.utils.meshes import load_mesh

from ..sensing_target import SensingTarget
from .parameters import MODEL_2, LobeParameters, get_target_parameters
from .scattering_model import TR38901ScatteringModel

_HUMAN_SCATTERING_POINT_HEIGHT = 1.5 / 1.75


def _validate_dimension(name: str, value: float) -> float:
    val = float(value)
    if val <= 0.0:
        raise ValueError(f"`{name}` must be strictly positive")
    return val


class TR38901SensingTarget(SensingTarget):
    """Sensing target following 3GPP TR 38.901, clause 7.9.2."""

    def __init__(
        self,
        name: str,
        object_type: str,
        model_type: int = MODEL_2,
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
        random_sigma_s: bool | None = None,
        random_phases: bool | None = None,
        random_xpr: bool | None = None,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        parameters = get_target_parameters(object_type, model_type)
        given_dimensions = (length, width, height)
        has_dimensions = any(v is not None for v in given_dimensions)
        has_mesh = (vertices is not None) or (faces is not None)

        if has_mesh and fname is not None:
            raise ValueError("Only one of (`vertices`, `faces`) and `fname` can be provided")
        if (has_mesh or fname is not None) and has_dimensions:
            raise ValueError("A mesh and cuboid dimensions are mutually exclusive")

        if fname is not None:
            vertices, faces = load_mesh(fname)
            has_mesh = True

        if has_mesh:
            v_np = (
                vertices.detach().cpu().numpy()
                if isinstance(vertices, torch.Tensor)
                else np.asarray(vertices, dtype=np.float32)
            )
            extents = v_np.max(axis=0) - v_np.min(axis=0)
            dimensions = tuple(float(x) for x in extents)
            if any(x <= 0.0 for x in dimensions):
                raise ValueError("The mesh AABB must have strictly positive dimensions")
            geometry: Dict[str, Any] = {"vertices": vertices, "faces": faces}
        else:
            dimensions = tuple(
                default if given is None else _validate_dimension(dname, given)
                for dname, given, default in zip(
                    ("length", "width", "height"),
                    given_dimensions,
                    parameters.dimensions,
                )
            )
            geometry = dict(zip(("length", "width", "height"), dimensions))

        self._object_type = object_type
        self._model_type = model_type
        self._length, self._width, self._height = dimensions

        positions = self._build_scattering_point_positions(
            parameters.lobes, parameters.num_scattering_points
        )
        random_flags = {
            k: v
            for k, v in (
                ("random_sigma_s", random_sigma_s),
                ("random_phases", random_phases),
                ("random_xpr", random_xpr),
            )
            if v is not None
        }
        scattering_model = TR38901ScatteringModel(
            object_type, model_type, positions, **random_flags
        )

        super().__init__(
            name=name,
            scattering_model=scattering_model,
            color=color,
            display_opacity=display_opacity,
            position=position,
            orientation=orientation,
            look_at=look_at,
            velocity=velocity,
            dtype=dtype,
            device=device,
            **geometry,
        )

    @property
    def object_type(self) -> str:
        return self._object_type

    @property
    def model_type(self) -> int:
        return self._model_type

    @property
    def length(self) -> float:
        return self._length * float(self.scaling[0].item())

    @property
    def width(self) -> float:
        return self._width * float(self.scaling[1].item())

    @property
    def height(self) -> float:
        return self._height * float(self.scaling[2].item())

    @property
    def dimensions(self) -> Dict[str, float]:
        return {"length": self.length, "width": self.width, "height": self.height}

    def clone(self, name: str | None = None) -> TR38901SensingTarget:
        clone_name = name if name is not None else f"{self.name}-clone"
        cloned = TR38901SensingTarget(
            name=clone_name,
            object_type=self.object_type,
            model_type=self.model_type,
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
        cloned._length = self._length
        cloned._width = self._width
        cloned._height = self._height
        cloned._scattering_model = self._scattering_model
        cloned.scaling = self.scaling.clone()
        return cloned

    def _build_scattering_point_positions(
        self,
        lobes: Tuple[LobeParameters, ...],
        num_scattering_points: int,
    ) -> torch.Tensor:
        if num_scattering_points == 1:
            height = 0.5 * self._height
            if self._object_type == "human":
                height = _HUMAN_SCATTERING_POINT_HEIGHT * self._height
            return torch.tensor([[0.0, 0.0, height - 0.5 * self._height]], dtype=torch.float32)

        positions = {
            "front": (0.5 * self._length, 0.0, 0.0),
            "back": (-0.5 * self._length, 0.0, 0.0),
            "left": (0.0, 0.5 * self._width, 0.0),
            "right": (0.0, -0.5 * self._width, 0.0),
            "roof": (0.0, 0.0, 0.5 * self._height),
        }
        try:
            selected = [positions[lobe.name] for lobe in lobes]
        except KeyError as err:
            raise ValueError(
                f"No position defined for scattering point '{err.args[0]}' "
                f"of '{self._object_type}'"
            ) from err
        return torch.tensor(selected, dtype=torch.float32)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name='{self.name}', "
            f"object_type='{self._object_type}', model_type={self._model_type}, "
            f"length={self.length}, width={self.width}, height={self.height})"
        )

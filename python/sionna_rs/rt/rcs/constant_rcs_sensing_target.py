#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Sensing target with a single scattering point of constant RCS.

Ported from ``sionna/rt/rcs/constant_rcs_sensing_target.py`` (Sionna RT 2.2.1).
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

from .cpm import ConstantCPM
from .rcs import ConstantRCS
from .scattering_model import ScatteringModel
from .sensing_target import SensingTarget

DEFAULT_DIMENSIONS = (0.3, 0.3, 0.3)


def _validate_dimension(name: str, value: float) -> float:
    val = float(value)
    if val <= 0.0:
        raise ValueError(f"`{name}` must be strictly positive")
    return val


class ConstantRCSSensingTarget(SensingTarget):
    r"""Sensing target with a single scattering point of constant RCS at ``(0, 0, 0)``."""

    def __init__(
        self,
        name: str,
        sigma: float | torch.Tensor = 1.0,
        xpr_db: float | torch.Tensor | None = None,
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
        given_dimensions = (length, width, height)
        has_dimensions = any(v is not None for v in given_dimensions)
        has_mesh = (vertices is not None) or (faces is not None)

        if has_mesh and fname is not None:
            raise ValueError("Only one of (`vertices`, `faces`) and `fname` can be provided")
        if (has_mesh or fname is not None) and has_dimensions:
            raise ValueError(
                "A mesh and cuboid dimensions are mutually exclusive"
            )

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
                    ("length", "width", "height"), given_dimensions, DEFAULT_DIMENSIONS
                )
            )
            geometry = dict(zip(("length", "width", "height"), dimensions))

        self._length, self._width, self._height = dimensions
        self._rcs = ConstantRCS(sigma=sigma)
        self._cpm = ConstantCPM(xpr_db=xpr_db)
        scattering_model = ScatteringModel(
            [0.0, 0.0, 0.0], rcs=self._rcs, cpm=self._cpm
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
    def rcs(self) -> ConstantRCS:
        return self._rcs

    @property
    def cpm(self) -> ConstantCPM:
        return self._cpm

    @property
    def sigma(self) -> torch.Tensor:
        return self._rcs.sigma

    @sigma.setter
    def sigma(self, sigma: float | torch.Tensor) -> None:
        self._rcs.sigma = sigma

    @property
    def xpr_db(self) -> torch.Tensor | None:
        return self._cpm.xpr_db

    @xpr_db.setter
    def xpr_db(self, xpr_db: float | torch.Tensor | None) -> None:
        self._cpm.xpr_db = xpr_db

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

    def clone(self, name: str | None = None) -> ConstantRCSSensingTarget:
        clone_name = name if name is not None else f"{self.name}-clone"
        cloned = ConstantRCSSensingTarget(
            name=clone_name,
            sigma=self.sigma,
            xpr_db=self.xpr_db,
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
        cloned._rcs = self._rcs
        cloned._cpm = self._cpm
        cloned._scattering_model = self._scattering_model
        cloned.scaling = self.scaling.clone()
        return cloned

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name='{self.name}', sigma={self.sigma}, "
            f"xpr_db={self.xpr_db}, length={self.length}, width={self.width}, "
            f"height={self.height})"
        )

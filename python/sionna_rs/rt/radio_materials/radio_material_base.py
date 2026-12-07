#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Base class for radio materials.

Ported from Sionna RT 2.2.1: ``sionna/rt/radio_materials/radio_material_base.py``.
Pure PyTorch implementation with zero Mitsuba/Dr.Jit dependencies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import random
from typing import Any, Callable, Tuple
import weakref

import torch
import torch.nn as nn

# Pastel1-like default RGB palette used when no explicit color is supplied.
_DEFAULT_PALETTE: Tuple[Tuple[float, float, float], ...] = (
    (0.984, 0.706, 0.682),
    (0.702, 0.804, 0.890),
    (0.800, 0.922, 0.773),
    (0.871, 0.796, 0.894),
    (0.996, 0.851, 0.651),
    (1.000, 1.000, 0.800),
    (0.898, 0.847, 0.741),
    (0.992, 0.855, 0.925),
    (0.949, 0.949, 0.949),
)


class RadioMaterialBase(nn.Module, ABC):
    r"""Abstract base class for radio materials.

    A radio material defines how an object scatters, reflects, and transmits
    incident electromagnetic waves.

    Parameters
    ----------
    name : str
        Unique name of the material. Any leading ``"mat-"`` prefix is stripped.
    frequency_update_callback : Callable, optional
        Callable ``f(frequency) -> (relative_permittivity, conductivity)`` invoked
        when the operating frequency changes.
    color : Tuple[float, float, float], optional
        RGB display color with components in ``[0, 1]``. If ``None``, a random
        pastel color is chosen.
    is_placeholder : bool, default ``False``
        Whether this material instance is a placeholder awaiting replacement.
    dtype : torch.dtype, default ``torch.float32``
        Floating-point dtype for material tensors.
    device : torch.device or str, optional
        Device for material tensors. Defaults to CPU.
    """

    def __init__(
        self,
        name: str | None = None,
        frequency_update_callback: Callable[[Any], Tuple[Any, Any]] | None = None,
        color: Tuple[float, float, float] | None = None,
        is_placeholder: bool = False,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()

        if name is None:
            raise ValueError("`name` is required")
        if name.startswith("mat-"):
            name = name[4:]
        self._name: str = name

        self._scene: Callable[[], Any] = lambda: None
        self._frequency_update_callback = frequency_update_callback
        self._is_placeholder: bool = bool(is_placeholder)
        self._dtype: torch.dtype = dtype
        self._device: torch.device = (
            torch.device(device) if device is not None else torch.device("cpu")
        )

        if color is None:
            self._color: Tuple[float, float, float] = random.choice(_DEFAULT_PALETTE)
        else:
            self.color = color

    def _apply(self, fn):
        super()._apply(fn)
        probe = fn(torch.empty(0, dtype=self._dtype, device=self._device))
        self._dtype = probe.dtype
        self._device = probe.device
        return self

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def name(self) -> str:
        """Read-only name of the radio material."""
        return self._name

    @property
    def color(self) -> Tuple[float, float, float]:
        """RGB color tuple with components in ``[0, 1]``."""
        return self._color

    @color.setter
    def color(self, new_color: Tuple[float, float, float]) -> None:
        if len(new_color) != 3:
            raise ValueError(
                "Color must be a tuple of three RGB components in the range [0, 1]"
            )
        if min(new_color) < 0.0 or max(new_color) > 1.0:
            raise ValueError("Color components must be in the range [0, 1]")
        self._color = (float(new_color[0]), float(new_color[1]), float(new_color[2]))

    @property
    def is_placeholder(self) -> bool:
        """Whether this material is a placeholder."""
        return self._is_placeholder

    @is_placeholder.setter
    def is_placeholder(self, value: bool) -> None:
        self._is_placeholder = bool(value)

    @property
    def frequency_update_callback(self) -> Callable[[Any], Tuple[Any, Any]] | None:
        """Callback ``f(frequency) -> (relative_permittivity, conductivity)``."""
        return self._frequency_update_callback

    @frequency_update_callback.setter
    def frequency_update_callback(
        self, value: Callable[[Any], Tuple[Any, Any]] | None
    ) -> None:
        self._frequency_update_callback = value
        self.frequency_update()

    def frequency_update(self, frequency: float | torch.Tensor | None = None) -> None:
        """Update frequency-dependent material parameters (no-op by default)."""

    @property
    def scene(self) -> Any:
        """Scene that uses this radio material (weak reference)."""
        return self._scene()

    @scene.setter
    def scene(self, scene: Any) -> None:
        if (self._scene() is not None) and (self._scene() is not scene):
            raise ValueError(
                f"Radio material ('{self.name}') already used by another scene."
            )
        self._scene = weakref.ref(scene) if scene is not None else (lambda: None)

    def _detach_from_scene(self) -> None:
        """Clear the reference to the scene to which this material belonged."""
        self._scene = lambda: None

    @property
    def is_used(self) -> bool:
        """Return ``True`` if at least one object in the scene uses this material."""
        scene = self.scene
        if scene is None:
            return False
        return any(o.radio_material is self for o in scene.objects.values())

    @abstractmethod
    def eval_reflection(
        self,
        k_i: torch.Tensor,
        n_hat: torch.Tensor,
        frequency: float | torch.Tensor | None = None,
        *,
        to_world: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the 4x4 real-valued specular reflection Jones matrix."""

    @abstractmethod
    def eval_refraction(
        self,
        k_i: torch.Tensor,
        n_hat: torch.Tensor,
        frequency: float | torch.Tensor | None = None,
        *,
        to_world: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the 4x4 real-valued refraction (transmission) Jones matrix."""

    @abstractmethod
    def eval_diffuse(
        self,
        k_i: torch.Tensor,
        k_s: torch.Tensor,
        n_hat: torch.Tensor,
        e_i: torch.Tensor,
        solid_angle: float | torch.Tensor,
        frequency: float | torch.Tensor | None = None,
        *,
        to_world: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the 4x4 real-valued diffuse reflection Jones matrix."""

    def to_string(self) -> str:
        """Return a human-readable description of the material."""
        return f"{type(self).__name__}(name={self._name!r})"

    def __repr__(self) -> str:
        return self.to_string()

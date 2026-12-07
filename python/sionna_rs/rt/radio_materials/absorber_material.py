#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Fully absorbing radio material.

Ported from Sionna RT 2.2.1: ``sionna/rt/radio_materials/absorber_material.py``.
Pure PyTorch implementation with zero Mitsuba/Dr.Jit dependencies.
"""

from __future__ import annotations

from typing import Tuple

import torch

from .radio_material_base import RadioMaterialBase


class AbsorberMaterial(RadioMaterialBase):
    r"""Radio material that absorbs all incident electromagnetic energy.

    Specular reflection, refraction (transmission), and diffuse scattering all
    evaluate to identically zero 4x4 Jones matrices.

    Parameters
    ----------
    name : str
        Unique name of the material.
    color : Tuple[float, float, float], optional
        RGB display color in ``[0, 1]``.
    is_placeholder : bool, default ``False``
        Whether this material is a placeholder.
    dtype : torch.dtype, default ``torch.float32``
        Floating-point dtype for output tensors.
    device : torch.device or str, optional
        Device for output tensors.
    """

    def __init__(
        self,
        name: str | None = None,
        color: Tuple[float, float, float] | None = None,
        is_placeholder: bool = False,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(
            name=name,
            frequency_update_callback=None,
            color=color,
            is_placeholder=is_placeholder,
            dtype=dtype,
            device=device,
        )

    def _zero_jones(
        self,
        *vecs: torch.Tensor,
    ) -> torch.Tensor:
        batch_shapes = []
        for v in vecs:
            t = v if isinstance(v, torch.Tensor) else torch.as_tensor(v)
            batch_shapes.append(t.shape[:-1])
        batch_shape = torch.broadcast_shapes(*batch_shapes)
        return torch.zeros(
            (*batch_shape, 4, 4), dtype=self._dtype, device=self._device
        )

    def eval_reflection(
        self,
        k_i: torch.Tensor,
        n_hat: torch.Tensor,
        frequency: float | torch.Tensor | None = None,
        *,
        to_world: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return a zero 4x4 Jones matrix."""
        return self._zero_jones(k_i, n_hat)

    def eval_refraction(
        self,
        k_i: torch.Tensor,
        n_hat: torch.Tensor,
        frequency: float | torch.Tensor | None = None,
        *,
        to_world: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return a zero 4x4 Jones matrix."""
        return self._zero_jones(k_i, n_hat)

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
        """Return a zero 4x4 Jones matrix."""
        return self._zero_jones(k_i, k_s, n_hat)

    def to_string(self) -> str:
        return "AbsorberMaterial"


# Alias matching Sionna RT 2.2.1's class name
AbsorberRadioMaterial = AbsorberMaterial

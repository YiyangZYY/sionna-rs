#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""ITU-R P.2040-3/4 frequency-dependent radio materials.

Ported from Sionna RT 2.2.1: ``sionna/rt/radio_materials/itu_material.py``.
Pure PyTorch implementation with zero Mitsuba/Dr.Jit dependencies.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch

from .itu import ITU_MATERIALS_PROPERTIES, itu_material_properties
from .radio_material import DEFAULT_THICKNESS, RadioMaterial
from .scattering_pattern import ScatteringPattern


class ITURadioMaterial(RadioMaterial):
    r"""Radio material implementing the ITU-R P.2040-3/4 recommendation.

    Inherits from :class:`RadioMaterial` and automatically updates
    ``relative_permittivity`` and ``conductivity`` whenever ``frequency``
    changes (via :meth:`frequency_update`, assigning ``scene``, or passing
    ``frequency`` to evaluation methods).

    Parameters
    ----------
    name : str
        Unique name of the material.
    itu_type : str
        ITU material identifier, a key of :data:`ITU_MATERIALS_PROPERTIES`.
    thickness : float or torch.Tensor, optional
        Material thickness [m]. Defaults to ``0.1``.
    scattering_coefficient : float or torch.Tensor, default ``0.0``
        Scattering coefficient :math:`S \in [0, 1]`.
    xpd_coefficient : float or torch.Tensor, default ``0.0``
        Cross-polarization discrimination coefficient :math:`K_x \in [0, 1]`.
    scattering_pattern : str or ScatteringPattern, default ``"lambertian"``
        Scattering pattern name or instance.
    color : Tuple[float, float, float], optional
        RGB display color in ``[0, 1]``. Defaults to the ITU material color.
    frequency : float or torch.Tensor, optional
        If provided, immediately initializes ``relative_permittivity`` and
        ``conductivity`` at this frequency [Hz].
    dtype : torch.dtype, default ``torch.float32``
        Floating-point dtype for material parameters.
    device : torch.device or str, optional
        Device for material parameters.
    **kwargs
        Additional keyword arguments forwarded to the scattering pattern.
    """

    ITU_MATERIAL_COLORS: Dict[str, Tuple[float, float, float]] = {
        "vacuum": (1.0, 1.0, 1.0),
        "marble": (0.701, 0.644, 0.485),
        "concrete": (0.539, 0.539, 0.539),
        "wood": (0.266, 0.109, 0.060),
        "metal": (0.220, 0.220, 0.254),
        "brick": (0.402, 0.112, 0.087),
        "glass": (0.168, 0.139, 0.509),
        "floorboard": (0.539, 0.386, 0.025),
        "ceiling_board": (0.376, 0.539, 0.117),
        "chipboard": (0.509, 0.159, 0.323),
        "plasterboard": (0.051, 0.539, 0.133),
        "plywood": (0.136, 0.076, 0.539),
        "clear_acrylic": (0.8, 0.9, 0.95),
        "vinyl_tile": (0.75, 0.75, 0.72),
        "carpet_tile": (0.32, 0.35, 0.42),
        "asphalt_concrete": (0.18, 0.18, 0.18),
        "very_dry_ground": (0.539, 0.319, 0.223),
        "medium_dry_ground": (0.539, 0.181, 0.076),
        "wet_ground": (0.539, 0.027, 0.147),
    }

    def __init__(
        self,
        name: str | None = None,
        itu_type: str | None = None,
        thickness: float | torch.Tensor | None = None,
        scattering_coefficient: float | torch.Tensor = 0.0,
        xpd_coefficient: float | torch.Tensor = 0.0,
        scattering_pattern: str | ScatteringPattern = "lambertian",
        color: Tuple[float, float, float] | None = None,
        frequency: float | torch.Tensor | None = None,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
        **kwargs: Any,
    ) -> None:
        if name is None:
            raise ValueError("`name` is required")
        if itu_type is None:
            raise ValueError("`itu_type` is required")
        if itu_type not in ITU_MATERIALS_PROPERTIES:
            raise ValueError(f'Invalid ITU material type "{itu_type}"')
        if thickness is None:
            thickness = DEFAULT_THICKNESS

        self._itu_type: str = itu_type

        if color is None:
            color = ITURadioMaterial.ITU_MATERIAL_COLORS.get(itu_type, (0.5, 0.5, 0.5))

        def _cb(f: float | torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            return itu_material_properties(
                itu_type, f, dtype=self._dtype, device=self._device
            )

        super().__init__(
            name=name,
            thickness=thickness,
            scattering_coefficient=scattering_coefficient,
            xpd_coefficient=xpd_coefficient,
            scattering_pattern=scattering_pattern,
            frequency_update_callback=_cb,
            color=color,
            dtype=dtype,
            device=device,
            **kwargs,
        )

        if frequency is not None:
            self.frequency_update(frequency)

    @property
    def itu_type(self) -> str:
        """ITU material type identifier."""
        return self._itu_type

    def to_string(self) -> str:
        return (
            f"ITURadioMaterial type={self._itu_type}\n"
            f"                 eta_r={self._eta_r.item():.3f}\n"
            f"                 sigma={self._sigma.item():.3f}\n"
            f"                 thickness={self._d.item():.3f}\n"
            f"                 scattering_coefficient={self._s.item():.3f}\n"
            f"                 xpd_coefficient={self._kx.item():.3f}"
        )

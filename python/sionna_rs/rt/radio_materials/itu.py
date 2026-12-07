#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Material properties from Section 2.1.4 of recommendation ITU-R P.2040.

Ported from Sionna RT 2.2.1: ``sionna/rt/radio_materials/itu.py``.
Pure PyTorch implementation with zero Mitsuba/Dr.Jit dependencies.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

# Data structure storing the properties from Table 3 of ITU-R P.2040-3/4.
# A material can be mapped to multiple frequency ranges, each with a
# different set of parameters.
#
# Structure:
#   material_name: { (min_freq [GHz], max_freq [GHz]): (a, b, c, d) }
ITU_MATERIALS_PROPERTIES: Dict[str, Dict[Tuple[float, float], Tuple[float, float, float, float]]] = {
    "vacuum": {
        (0.001, 100.0): (1.0, 0.0, 0.0, 0.0),
    },
    "concrete": {
        (1.0, 100.0): (5.24, 0.0, 0.0462, 0.7822),
        (110.0, 330.0): (5.17, 0.0, 0.0145, 1.0900),
    },
    "brick": {
        (1.0, 40.0): (3.91, 0.0, 0.0238, 0.16),
        (110.0, 330.0): (4.15, 0.0, 0.0006, 1.5712),
    },
    "plasterboard": {
        (1.0, 100.0): (2.73, 0.0, 0.0085, 0.9395),
        (110.0, 330.0): (2.56, 0.0, 0.0001, 1.7799),
        (100.0, 400.0): (2.65, 0.0, 0.0002, 1.598),
    },
    "wood": {
        (0.001, 100.0): (1.99, 0.0, 0.0047, 1.0718),
        (110.0, 330.0): (1.82, 0.0, 0.0040, 1.0761),
        (100.0, 400.0): (2.1183, 0.0, 0.0055, 1.1113),
    },
    "glass": {
        (0.1, 100.0): (6.31, 0.0, 0.0036, 1.3394),
        (220.0, 450.0): (5.79, 0.0, 0.0004, 1.658),
        (100.0, 400.0): (6.5767, 0.0, 0.0012, 1.4697),
    },
    "clear_acrylic": {
        (110.0, 330.0): (2.58, 0.0, 0.0001, 1.6524),
    },
    "ceiling_board": {
        (1.0, 100.0): (1.48, 0.0, 0.0011, 1.0750),
        (220.0, 450.0): (1.52, 0.0, 0.0029, 1.029),
        (100.0, 400.0): (1.2567, 0.0, 0.00013, 1.454),
    },
    "chipboard": {
        (1.0, 100.0): (2.58, 0.0, 0.0217, 0.7800),
        (100.0, 200.0): (2.16, 0.0, 0.0023, 1.359),
    },
    "plywood": {
        (1.0, 40.0): (2.71, 0.0, 0.33, 0.0),
        (110.0, 330.0): (1.94, 0.0, 0.0067, 0.9982),
        (100.0, 400.0): (2.17, 0.0, 0.0063, 1.045),
    },
    "marble": {
        (1.0, 60.0): (7.074, 0.0, 0.0055, 0.9262),
        (110.0, 330.0): (7.94, 0.0, 0.0001, 1.7330),
        (100.0, 400.0): (8.62, 0.0, 0.0027, 1.15),
    },
    "floorboard": {
        (50.0, 100.0): (3.66, 0.0, 0.0044, 1.3515),
        (220.0, 300.0): (5.27, 0.0, 2.22e-17, 7.3413),
        (300.0, 400.0): (5.27, 0.0, 0.0003, 2.0298),
        (400.0, 450.0): (5.27, 0.0, 49.8726, 0.0),
        (100.0, 400.0): (3.1575, 0.0, 0.001675, 1.32775),
    },
    "vinyl_tile": {
        (1.0, 40.0): (3.62, 0.0, 0.0051, 0.8422),
    },
    "carpet_tile": {
        (1.0, 40.0): (2.08, 0.0, 0.0009, 0.8200),
    },
    "asphalt_concrete": {
        (1.0, 40.0): (4.83, 0.0, 0.0108, 1.3969),
    },
    "metal": {
        (1.0, 100.0): (1.0, 0.0, 1e7, 0.0),
    },
    "very_dry_ground": {
        (1.0, 10.0): (3.0, 0.0, 0.00015, 2.52),
    },
    "medium_dry_ground": {
        (1.0, 10.0): (15.0, -0.1, 0.035, 1.63),
    },
    "wet_ground": {
        (1.0, 10.0): (30.0, -0.4, 0.15, 1.30),
    },
}


def itu_material_properties(
    itu_type: str,
    frequency: float | torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Evaluates the real component of the relative permittivity and the
    conductivity [S/m] of the ITU material ``itu_type`` at ``frequency`` [Hz].

    Implements the model from Section 2.1.4 of recommendation ITU-R P.2040-3/4:

    .. math::

        \varepsilon_r = a f_{\mathrm{GHz}}^b, \qquad
        \sigma = c f_{\mathrm{GHz}}^d

    Parameters
    ----------
    itu_type : str
        Name of the ITU material. Must be a key of :data:`ITU_MATERIALS_PROPERTIES`.
    frequency : float or torch.Tensor
        Frequency [Hz].
    dtype : torch.dtype, optional
        Output tensor dtype. Defaults to ``frequency.dtype`` if ``frequency`` is
        a floating-point tensor, otherwise ``torch.float32``.
    device : torch.device or str, optional
        Output tensor device. Defaults to ``frequency.device`` if ``frequency``
        is a tensor, otherwise CPU.

    Returns
    -------
    relative_permittivity : torch.Tensor
        Real component of the relative permittivity :math:`\varepsilon_r`.
    conductivity : torch.Tensor
        Conductivity :math:`\sigma` [S/m].
    """
    if itu_type not in ITU_MATERIALS_PROPERTIES:
        raise ValueError(f"Unknown ITU material '{itu_type}'")
    props = ITU_MATERIALS_PROPERTIES[itu_type]

    if isinstance(frequency, torch.Tensor):
        out_dtype = dtype if dtype is not None else (
            frequency.dtype if frequency.is_floating_point() else torch.float32
        )
        out_device = torch.device(device) if device is not None else frequency.device
        f_tensor = frequency.to(device=out_device, dtype=out_dtype)
        f_ghz_val = float(frequency.detach().reshape(-1)[0].double().item()) / 1e9
    else:
        out_dtype = dtype if dtype is not None else torch.float32
        out_device = torch.device(device) if device is not None else torch.device("cpu")
        f_tensor = torch.tensor(float(frequency), dtype=out_dtype, device=out_device)
        f_ghz_val = float(frequency) / 1e9

    f_ghz = f_tensor / 1e9

    valid_freq = False
    a = b = c = d = 0.0
    for f_ranges, params in props.items():
        if f_ranges[0] <= f_ghz_val <= f_ranges[1]:
            a, b, c, d = params
            valid_freq = True
            break

    if not valid_freq:
        raise ValueError(
            f"Properties of ITU material '{itu_type}' are not defined for this frequency"
        )

    eta_r = a * torch.pow(f_ghz, b)
    sigma = c * torch.pow(f_ghz, d)
    return eta_r, sigma


# Alias matching Sionna RT's internal function name
itu_material = itu_material_properties

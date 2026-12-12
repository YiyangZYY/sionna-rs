#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Classes and functions related to Radar Cross-Section (RCS).

Ported from ``sionna/rt/rcs/rcs.py`` (Sionna RT 2.2.1).
Pure PyTorch implementation with zero Mitsuba or Dr.Jit dependencies.
"""

from __future__ import annotations

from typing import Callable, Dict

import torch

RCSCallable = Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]

# Global registry mapping names to RCS callables.
rcs_registry: Dict[str, RCSCallable] = {}


def register_rcs(name: str, rcs_callable: RCSCallable) -> None:
    """Register a radar cross-section (RCS) callable under ``name``."""
    if not isinstance(name, str):
        raise ValueError("`name` must be a string")
    if not callable(rcs_callable):
        raise ValueError("`rcs_callable` must be a callable")
    rcs_registry[name] = rcs_callable


def unregister_rcs(name: str) -> None:
    """Unregister a previously registered RCS callable."""
    if not isinstance(name, str):
        raise ValueError("`name` must be a string")
    if name not in rcs_registry:
        raise KeyError(f"RCS callable '{name}' is not registered")
    del rcs_registry[name]


def get_rcs(name: str) -> RCSCallable:
    """Return a registered RCS callable."""
    if not isinstance(name, str):
        raise ValueError("`name` must be a string")
    try:
        return rcs_registry[name]
    except KeyError as err:
        raise ValueError(f"RCS callable {name} not found") from err


def _resolve_rcs(rcs: str | RCSCallable) -> RCSCallable:
    """Resolve a registered RCS name or callable to a callable."""
    if isinstance(rcs, str):
        return get_rcs(rcs)
    if callable(rcs):
        return rcs
    raise ValueError("RCS must be callable or string")


class ConstantRCS:
    r"""Direction-independent radar cross-section callable :math:`\sigma` [m^2].

    Parameters
    ----------
    sigma : float or torch.Tensor, default 1.0
        Bistatic radar cross-section :math:`\sigma` [:math:`\text{m}^2`].
    """

    def __init__(self, sigma: float | torch.Tensor = 1.0) -> None:
        self._sigma: torch.Tensor = torch.tensor(1.0, dtype=torch.float32)
        self.sigma = sigma

    @property
    def sigma(self) -> torch.Tensor:
        """Bistatic radar cross-section [m^2]."""
        return self._sigma

    @sigma.setter
    def sigma(self, sigma: float | torch.Tensor) -> None:
        val = (
            sigma
            if isinstance(sigma, torch.Tensor)
            else torch.tensor(float(sigma), dtype=torch.float32)
        )
        if bool((val < 0.0).any().item()):
            raise ValueError("Cross-section must be non-negative")
        self._sigma = val

    def __call__(
        self,
        k_i: torch.Tensor,
        k_s: torch.Tensor,
        seed: int = 0,
    ) -> torch.Tensor:
        """Evaluate constant RCS for incident ``k_i`` and scattered ``k_s``."""
        del k_s, seed
        batch_shape = k_i.shape[:-1]
        sigma = self._sigma.to(dtype=k_i.dtype, device=k_i.device)
        return torch.zeros(batch_shape, dtype=k_i.dtype, device=k_i.device) + sigma

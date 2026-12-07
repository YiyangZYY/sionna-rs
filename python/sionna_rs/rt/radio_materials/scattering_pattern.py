#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Scattering patterns for diffuse reflection.

Ported from Sionna RT 2.2.1: ``sionna/rt/radio_materials/scattering_pattern.py``.
Pure PyTorch implementation with zero Mitsuba/Dr.Jit dependencies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from numbers import Integral
from typing import Any, Callable, Dict, List

import torch
import torch.nn as nn


class _Registry:
    """Lightweight name-to-factory registry (mirrors ``sionna.rt.registry.Registry``)."""

    def __init__(self) -> None:
        self._registry: Dict[str, Any] = {}

    def register(self, obj: Any = None, name: str | None = None):
        if obj is None:
            def decorator(inner_obj: Any) -> Any:
                key = inner_obj.__name__ if name is None else name
                self._registry[key] = inner_obj
                return inner_obj
            return decorator

        key = obj.__name__ if name is None else name
        self._registry[key] = obj
        return obj

    def get(self, name: str) -> Any:
        if name not in self._registry:
            raise KeyError(f"No object found with name: {name}")
        return self._registry[name]

    def unregister(self, name: str) -> None:
        self._registry.pop(name, None)

    def list(self) -> List[str]:
        return list(self._registry.keys())


def _as_vec3(
    v: torch.Tensor | tuple[float, ...] | list[float],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Convert a 3D vector or batch of 3D vectors to a Tensor of shape ``(..., 3)``."""
    if isinstance(v, torch.Tensor):
        t = v.to(device=device, dtype=dtype)
    else:
        t = torch.as_tensor(v, dtype=dtype, device=device)
    if t.shape[-1] != 3:
        raise ValueError(f"Expected last dimension of size 3, got shape {tuple(t.shape)}")
    return t


class ScatteringPattern(nn.Module, ABC):
    r"""Abstract base class implementing a scattering pattern.

    Subclasses implement :meth:`eval` which evaluates the normalized scattering
    pattern :math:`f_{\mathrm{s}}(\hat{\mathbf{k}}_{\mathrm{i}}, \hat{\mathbf{k}}_{\mathrm{s}})`
    given incident propagation direction ``k_i``, scattered propagation
    direction ``k_s``, and optional surface normal ``n_hat`` (defaults to
    ``(0, 0, 1)``, i.e. local surface coordinates).
    """

    def __init__(
        self,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self._dtype = dtype
        self._device = torch.device(device) if device is not None else torch.device("cpu")

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def device(self) -> torch.device:
        return self._device

    def _apply(self, fn):
        super()._apply(fn)
        probe = fn(torch.empty(0, dtype=self._dtype, device=self._device))
        self._dtype = probe.dtype
        self._device = probe.device
        return self

    def _resolve_inputs(
        self,
        k_i: torch.Tensor | tuple[float, ...] | list[float],
        k_s: torch.Tensor | tuple[float, ...] | list[float],
        n_hat: torch.Tensor | tuple[float, ...] | list[float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ref_dtype = self._dtype
        ref_device = self._device
        for x in (k_i, k_s, n_hat):
            if isinstance(x, torch.Tensor):
                ref_dtype = x.dtype if x.is_floating_point() else ref_dtype
                ref_device = x.device
                break

        ki = _as_vec3(k_i, dtype=ref_dtype, device=ref_device)
        ks = _as_vec3(k_s, dtype=ref_dtype, device=ref_device)
        if n_hat is None:
            n = torch.tensor([0.0, 0.0, 1.0], dtype=ref_dtype, device=ref_device)
        else:
            n = _as_vec3(n_hat, dtype=ref_dtype, device=ref_device)
        ki, ks, n = torch.broadcast_tensors(ki, ks, n)
        return ki, ks, n

    @abstractmethod
    def eval(
        self,
        k_i: torch.Tensor,
        k_s: torch.Tensor,
        n_hat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Evaluate the scattering pattern.

        Parameters
        ----------
        k_i : torch.Tensor, shape ``(..., 3)``
            Unit direction of propagation of the incident wave (pointing toward
            the surface, so ``dot(k_i, n_hat) < 0``).
        k_s : torch.Tensor, shape ``(..., 3)``
            Unit direction of propagation of the scattered wave (pointing away
            from the surface, so ``dot(k_s, n_hat) >= 0``).
        n_hat : torch.Tensor, shape ``(..., 3)``, optional
            Unit surface normal. Defaults to ``(0, 0, 1)`` (local frame).

        Returns
        -------
        torch.Tensor, shape ``(...)``
            Normalized scattering pattern value :math:`f_{\mathrm{s}}`.
        """

    def forward(
        self,
        ki_local: torch.Tensor,
        ko_local: torch.Tensor,
        n_hat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate the scattering pattern (matches Sionna RT's ``__call__(ki_local, ko_local)``)."""
        return self.eval(ki_local, ko_local, n_hat=n_hat)


# Registry for scattering patterns
scattering_pattern_registry = _Registry()


def register_scattering_pattern(
    name: str,
    scattering_pattern_factory: Callable[..., ScatteringPattern],
) -> None:
    """Register a new factory method for a scattering pattern."""
    scattering_pattern_registry.register(scattering_pattern_factory, name)


@scattering_pattern_registry.register(name="lambertian")
class LambertianPattern(ScatteringPattern):
    r"""Lambertian scattering model from Degli-Esposti et al. (2007):

    .. math::

        f_{\mathrm{s}}(\hat{\mathbf{k}}_{\mathrm{i}}, \hat{\mathbf{k}}_{\mathrm{s}})
        = \frac{|\hat{\mathbf{k}}_{\mathrm{s}} \cdot \hat{\mathbf{n}}|}{\pi}
    """

    def eval(
        self,
        k_i: torch.Tensor,
        k_s: torch.Tensor,
        n_hat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, ks, n = self._resolve_inputs(k_i, k_s, n_hat)
        cos_theta_o = torch.abs((ks * n).sum(dim=-1))
        return cos_theta_o / math.pi


@scattering_pattern_registry.register(name="backscattering")
class BackscatteringPattern(ScatteringPattern):
    r"""Backscattering model from Degli-Esposti et al. (2007).

    Parameters
    ----------
    alpha_r : int, default 1
        Positive integer controlling the width of the lobe around the specular
        reflection direction.
    alpha_i : int, default 1
        Positive integer controlling the width of the lobe around the incoming
        direction.
    lambda_ : float or torch.Tensor, default 1.0
        Fraction of diffusely reflected energy in the specular lobe, in ``[0, 1]``.
    dtype : torch.dtype, default ``torch.float32``
        Data type for floating-point parameters.
    device : torch.device or str, optional
        Device for floating-point parameters.
    """

    def __init__(
        self,
        alpha_r: int = 1,
        alpha_i: int = 1,
        lambda_: float | torch.Tensor = 1.0,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(dtype=dtype, device=device)
        self.alpha_r = alpha_r
        self.alpha_i = alpha_i
        self.lambda_ = lambda_

    @property
    def alpha_r(self) -> int:
        return self._alpha_r

    @alpha_r.setter
    def alpha_r(self, v: int) -> None:
        if isinstance(v, bool) or not isinstance(v, Integral):
            raise TypeError("`alpha_r` must be an integer")
        if v < 1:
            raise ValueError("`alpha_r` must be greater than or equal to one")
        self._alpha_r = int(v)

    @property
    def alpha_i(self) -> int:
        return self._alpha_i

    @alpha_i.setter
    def alpha_i(self, v: int) -> None:
        if isinstance(v, bool) or not isinstance(v, Integral):
            raise TypeError("`alpha_i` must be an integer")
        if v < 1:
            raise ValueError("`alpha_i` must be greater than or equal to one")
        self._alpha_i = int(v)

    @property
    def lambda_(self) -> torch.Tensor:
        return self._lambda_

    @lambda_.setter
    def lambda_(self, v: float | torch.Tensor) -> None:
        if isinstance(v, torch.Tensor):
            t = v.to(device=self._device, dtype=self._dtype)
        else:
            t = torch.tensor(float(v), dtype=self._dtype, device=self._device)
        with torch.no_grad():
            if torch.any(~torch.isfinite(t) | (t < 0.0) | (t > 1.0)):
                raise ValueError("`lambda_` must be in the range [0,1]")
        if isinstance(v, torch.Tensor) and v.grad_fn is not None:
            self._parameters.pop("_lambda_", None)
            object.__setattr__(self, "_lambda_", t)
        else:
            req_grad = v.requires_grad if isinstance(v, torch.Tensor) else False
            self._lambda_ = nn.Parameter(t, requires_grad=req_grad)

    def eval(
        self,
        k_i: torch.Tensor,
        k_s: torch.Tensor,
        n_hat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ki, ks, n = self._resolve_inputs(k_i, k_s, n_hat)
        lam = self._lambda_.to(device=ki.device, dtype=ki.dtype)

        # Specular reflection direction: k_r = k_i - 2 (k_i . n_hat) n_hat
        ki_dot_n = (ki * n).sum(dim=-1, keepdim=True)
        k_r = ki - 2.0 * ki_dot_n * n

        cos_psi_r = (k_r * ks).sum(dim=-1)
        cos_psi_i = -(ki * ks).sum(dim=-1)

        v_r = torch.pow(0.5 * (1.0 + cos_psi_r), self._alpha_r)
        v_i = torch.pow(0.5 * (1.0 + cos_psi_i), self._alpha_i)
        w = lam * v_r + (1.0 - lam) * v_i

        # Normalization factor F_{alpha_r, alpha_i} from [Degli-Esposti07]
        cos_theta_i = -ki_dot_n.squeeze(-1)
        sin_theta_i_sqr = torch.clamp(1.0 - cos_theta_i * cos_theta_i, min=0.0)

        f_alpha_i = torch.zeros_like(cos_theta_i)
        f_alpha_r = torch.zeros_like(cos_theta_i)
        k_n = torch.zeros_like(cos_theta_i)

        alpha_max = max(self._alpha_i, self._alpha_r)
        for j in range(alpha_max + 1):
            if (j % 2) == 0:
                i_j = 2.0 * math.pi / (j + 1)
            else:
                idx = (j - 1) // 2
                coeff = math.comb(2 * idx, idx) / (2.0 ** (2 * idx))
                if idx == 0:
                    k_n = k_n + coeff
                else:
                    k_n = k_n + coeff * torch.pow(sin_theta_i_sqr, idx)
                i_j = cos_theta_i * k_n * (2.0 * math.pi / float(j + 1))

            if j <= self._alpha_i:
                f_alpha_i = f_alpha_i + i_j * math.comb(self._alpha_i, j)
            if j <= self._alpha_r:
                f_alpha_r = f_alpha_r + i_j * math.comb(self._alpha_r, j)

        f_alpha_i = f_alpha_i / (2.0 ** self._alpha_i)
        f_alpha_r = f_alpha_r / (2.0 ** self._alpha_r)

        f = lam * f_alpha_r + (1.0 - lam) * f_alpha_i
        return w / f


@scattering_pattern_registry.register(name="directive")
class DirectivePattern(BackscatteringPattern):
    r"""Directive scattering model from Degli-Esposti et al. (2007).

    Equivalent to :class:`BackscatteringPattern` with ``alpha_i=1`` and
    ``lambda_=1.0``.

    Parameters
    ----------
    alpha_r : int, default 1
        Positive integer controlling the width of the specular scattering lobe.
    dtype : torch.dtype, default ``torch.float32``
        Data type for floating-point parameters.
    device : torch.device or str, optional
        Device for floating-point parameters.
    """

    def __init__(
        self,
        alpha_r: int = 1,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(
            alpha_r=alpha_r,
            alpha_i=1,
            lambda_=1.0,
            dtype=dtype,
            device=device,
        )

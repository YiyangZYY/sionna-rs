#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Radio material model with Fresnel slab reflection/refraction and diffuse scattering.

Ported from Sionna RT 2.2.1:
- ``sionna/rt/radio_materials/radio_material.py``
- ``sionna/rt/utils/electromagnetics.py`` (complex permittivity, Fresnel slab coefficients)
- ``sionna/rt/utils/jones.py`` (Jones rotators and implicit world basis)
- ``sionna/rt/utils/geometry.py`` (spherical angles and unit vectors)

Pure PyTorch implementation with zero Mitsuba/Dr.Jit dependencies.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Tuple

from scipy.constants import epsilon_0, speed_of_light
import torch
import torch.nn as nn

from .radio_material_base import RadioMaterialBase
from .scattering_pattern import ScatteringPattern, scattering_pattern_registry

DEFAULT_FREQUENCY: float = 3.5e9
DEFAULT_THICKNESS: float = 0.1


###############################################################################
# Pure-PyTorch geometry, electromagnetics, and Jones calculus helpers
###############################################################################


def _safe_atan2(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Differentiable ``atan2(y, x)`` that returns 0 with finite gradients at (0, 0)."""
    both_zero = (x == 0.0) & (y == 0.0)
    safe_x = torch.where(both_zero, torch.ones_like(x), x)
    safe_y = torch.where(both_zero, torch.zeros_like(y), y)
    return torch.where(both_zero, torch.zeros_like(x), torch.atan2(safe_y, safe_x))


def theta_phi_from_unit_vec(v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute spherical angles ``(theta, phi)`` [rad] from unit vectors ``(..., 3)``."""
    rho_sqr = v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1]
    safe_rho_sqr = torch.where(rho_sqr > 0.0, rho_sqr, torch.ones_like(rho_sqr))
    rho = torch.where(rho_sqr > 0.0, torch.sqrt(safe_rho_sqr), torch.zeros_like(rho_sqr))
    theta = _safe_atan2(rho, v[..., 2])
    eps = torch.finfo(v.dtype).eps * 100.0
    phi = torch.where(rho < eps, torch.zeros_like(rho), _safe_atan2(v[..., 1], v[..., 0]))
    return theta, phi


def theta_hat(theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Compute spherical basis vector :math:`\\hat{\\boldsymbol{\\theta}}(\\theta, \\phi)`."""
    sin_t = torch.sin(theta)
    cos_t = torch.cos(theta)
    sin_p = torch.sin(phi)
    cos_p = torch.cos(phi)
    return torch.stack([cos_t * cos_p, cos_t * sin_p, -sin_t], dim=-1)


def implicit_basis_vector(k: torch.Tensor) -> torch.Tensor:
    """Implicit transverse reference basis vector for a wave propagating along ``k``."""
    theta, phi = theta_phi_from_unit_vec(k)
    v = theta_hat(theta, phi)

    near_pole = torch.abs(k[..., 2]) > (1.0 - 5e-7)
    fallback_ref = torch.zeros_like(k)
    fallback_ref[..., 0] = -1.0
    fallback = fallback_ref - (fallback_ref * k).sum(dim=-1, keepdim=True) * k
    norm = torch.linalg.norm(fallback, dim=-1, keepdim=True).clamp(min=1e-12)
    fallback = fallback / norm
    return torch.where(near_pole.unsqueeze(-1), fallback, v)


def transverse_basis_from_normal(
    k: torch.Tensor,
    normal: torch.Tensor,
) -> torch.Tensor:
    """Deterministic transverse electric basis vector orthogonal to ``k``."""
    basis = torch.linalg.cross(k, normal, dim=-1)
    sq_norm = (basis * basis).sum(dim=-1, keepdim=True)
    degenerate = sq_norm < 1e-12

    ref_x = torch.zeros_like(k)
    ref_x[..., 0] = 1.0
    ref_y = torch.zeros_like(k)
    ref_y[..., 1] = 1.0
    reference = torch.where((torch.abs(k[..., 0]) < 0.9).unsqueeze(-1), ref_x, ref_y)
    fallback = reference - (reference * k).sum(dim=-1, keepdim=True) * k
    basis = torch.where(degenerate, fallback, basis)
    norm = torch.linalg.norm(basis, dim=-1, keepdim=True).clamp(min=1e-12)
    return basis / norm


def jones_matrix_rotator(
    k: torch.Tensor,
    s_current: torch.Tensor,
    s_target: torch.Tensor,
) -> torch.Tensor:
    """2x2 change-of-basis matrix rotating a Jones vector from ``s_current`` to ``s_target``."""
    c = (s_current * s_target).sum(dim=-1)
    s = (k * torch.linalg.cross(s_current, s_target, dim=-1)).sum(dim=-1)
    row0 = torch.stack([c, s], dim=-1)
    row1 = torch.stack([-s, c], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def jones_matrix_from_real_imag(
    real: torch.Tensor,
    imag: torch.Tensor,
) -> torch.Tensor:
    """Build the 4x4 real-valued block matrix equivalent to ``real + 1j * imag``."""
    top = torch.cat([real, -imag], dim=-1)
    bot = torch.cat([imag, real], dim=-1)
    return torch.cat([top, bot], dim=-2)


def jones_matrix_to_world_implicit(
    c1: torch.Tensor,
    c2: torch.Tensor,
    to_world: torch.Tensor,
    k_in_local: torch.Tensor,
    k_out_local: torch.Tensor,
) -> torch.Tensor:
    """Build the 4x4 real-valued Jones matrix in the world implicit frame."""
    z_hat = torch.zeros_like(k_in_local)
    z_hat[..., 2] = 1.0
    si_target_local = transverse_basis_from_normal(k_in_local, z_hat)
    so_current_local = si_target_local

    k_in_world = torch.einsum("...ij,...j->...i", to_world, k_in_local)
    k_out_world = torch.einsum("...ij,...j->...i", to_world, k_out_local)

    to_local = to_world.transpose(-1, -2)
    si_current_world = implicit_basis_vector(k_in_world)
    si_current_local = torch.einsum("...ij,...j->...i", to_local, si_current_world)
    in_rotator = jones_matrix_rotator(k_in_local, si_current_local, si_target_local)

    so_current_world = torch.einsum("...ij,...j->...i", to_world, so_current_local)
    so_target_world = implicit_basis_vector(k_out_world)
    out_rotator = jones_matrix_rotator(k_out_world, so_current_world, so_target_world)

    c1_b, c2_b = torch.broadcast_tensors(c1, c2)
    diag_r = torch.stack([c1_b.real, c2_b.real], dim=-1).unsqueeze(-2)
    diag_i = torch.stack([c1_b.imag, c2_b.imag], dim=-1).unsqueeze(-2)

    real = (out_rotator * diag_r) @ in_rotator
    imag = (out_rotator * diag_i) @ in_rotator
    return jones_matrix_from_real_imag(real, imag)


def _frame_from_normal(n_hat: torch.Tensor) -> torch.Tensor:
    """Construct a right-handed 3x3 ``to_world`` matrix ``[s, t, n_hat]`` from unit normal ``n_hat``."""
    ref_y = torch.zeros_like(n_hat)
    ref_y[..., 1] = 1.0
    ref_x = torch.zeros_like(n_hat)
    ref_x[..., 0] = 1.0
    ref = torch.where((torch.abs(n_hat[..., 1]) < 0.9).unsqueeze(-1), ref_y, ref_x)
    s = torch.linalg.cross(ref, n_hat, dim=-1)
    s = s / torch.linalg.norm(s, dim=-1, keepdim=True).clamp(min=1e-12)
    t = torch.linalg.cross(n_hat, s, dim=-1)
    return torch.stack([s, t, n_hat], dim=-1)


def complex_relative_permittivity(
    eta_r: torch.Tensor,
    sigma: torch.Tensor,
    omega: torch.Tensor,
) -> torch.Tensor:
    r"""Compute the complex relative permittivity :math:`\eta = \varepsilon_r - j \frac{\sigma}{\omega \varepsilon_0}`."""
    eta_i = sigma / (omega * epsilon_0)
    eta_r_b, eta_i_b = torch.broadcast_tensors(eta_r, eta_i)
    return torch.complex(eta_r_b, -eta_i_b)


def _complex_sqrt(z: torch.Tensor) -> torch.Tensor:
    """Algebraic complex square root matching Sionna RT's ``complex_sqrt``."""
    x_r = z.real
    x_i = z.imag
    r_sqr = x_r * x_r + x_i * x_i
    r = torch.sqrt(torch.where(r_sqr > 0.0, r_sqr, torch.ones_like(r_sqr)))
    r = torch.where(r_sqr > 0.0, r, torch.zeros_like(r))

    pos = torch.clamp(0.5 * (r + x_r), min=0.0)
    neg = torch.clamp(0.5 * (r - x_r), min=0.0)
    y_r = torch.sqrt(torch.where(pos > 0.0, pos, torch.ones_like(pos)))
    y_r = torch.where(pos > 0.0, y_r, torch.zeros_like(y_r))
    y_i_mag = torch.sqrt(torch.where(neg > 0.0, neg, torch.ones_like(neg)))
    y_i_mag = torch.where(neg > 0.0, y_i_mag, torch.zeros_like(y_i_mag))
    y_i = torch.sign(x_i) * y_i_mag
    return torch.complex(y_r, y_i)


def fresnel_reflection_coefficients_simplified(
    cos_theta: torch.Tensor,
    eta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Compute simplified Fresnel TE and TM reflection coefficients for vacuum incidence."""
    sin_theta_sqr = 1.0 - cos_theta * cos_theta
    a = _complex_sqrt(eta - sin_theta_sqr)
    r_te = (cos_theta - a) / (cos_theta + a)
    r_tm = (eta * cos_theta - a) / (eta * cos_theta + a)
    return r_te, r_tm


def itu_coefficients_single_layer_slab(
    cos_theta: torch.Tensor,
    eta: torch.Tensor,
    d: torch.Tensor,
    wavelength: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""Compute single-layer slab TE/TM reflection and transmission coefficients (ITU-R P.2040 Eqs. 43-44)."""
    sin_theta_sqr = 1.0 - cos_theta * cos_theta
    q = (2.0 * math.pi * d / wavelength) * _complex_sqrt(eta - sin_theta_sqr)

    r_te_p, r_tm_p = fresnel_reflection_coefficients_simplified(cos_theta, eta)
    r_te_p_sqr = r_te_p * r_te_p
    r_tm_p_sqr = r_tm_p * r_tm_p

    exp_j_q = torch.exp(-1j * q)
    exp_j_2q = torch.exp(-2j * q)

    inv_denom_te = 1.0 / (1.0 - r_te_p_sqr * exp_j_2q)
    inv_denom_tm = 1.0 / (1.0 - r_tm_p_sqr * exp_j_2q)

    r_te = r_te_p * (1.0 - exp_j_2q) * inv_denom_te
    r_tm = r_tm_p * (1.0 - exp_j_2q) * inv_denom_tm
    t_te = (1.0 - r_te_p_sqr) * exp_j_q * inv_denom_te
    t_tm = (1.0 - r_tm_p_sqr) * exp_j_q * inv_denom_tm
    return r_te, r_tm, t_te, t_tm


###############################################################################
# RadioMaterial
###############################################################################


def eval_reflection_batched(
    k_i: torch.Tensor,
    n_hat: torch.Tensor,
    eta: torch.Tensor,
    thickness: torch.Tensor,
    scattering_coeff: torch.Tensor,
    wavelength: float | torch.Tensor,
) -> torch.Tensor:
    """Evaluate specular reflection 4x4 Jones matrices for a batch of mixed RadioMaterials in one call."""
    tw = _frame_from_normal(n_hat)
    ki_local = torch.einsum("...ji,...j->...i", tw, k_i)
    cos_theta_i = -ki_local[..., 2]
    r_te, r_tm, _, _ = itu_coefficients_single_layer_slab(
        cos_theta_i, eta, thickness, wavelength
    )
    ko_local = torch.stack(
        [ki_local[..., 0], ki_local[..., 1], -ki_local[..., 2]], dim=-1
    )
    jones = jones_matrix_to_world_implicit(r_te, r_tm, tw, ki_local, ko_local)
    reduction = torch.sqrt(torch.clamp(1.0 - scattering_coeff * scattering_coeff, min=0.0))
    return jones * reduction.unsqueeze(-1).unsqueeze(-1)


class RadioMaterial(RadioMaterialBase):
    r"""Radio material model based on ITU-R P.2040 single-layer slab Fresnel
    equations and diffuse scattering.

    All electromagnetic scalar parameters (``relative_permittivity``,
    ``conductivity``, ``thickness``, ``scattering_coefficient``,
    ``xpd_coefficient``) are stored as differentiable PyTorch parameters.

    Parameters
    ----------
    name : str
        Unique name of the material.
    thickness : float or torch.Tensor, optional
        Slab thickness :math:`d \ge 0` [m]. Defaults to ``0.1``.
    relative_permittivity : float or torch.Tensor, default ``1.0``
        Real part of relative permittivity :math:`\varepsilon_r \ge 1`.
    conductivity : float or torch.Tensor, default ``0.0``
        Conductivity :math:`\sigma \ge 0` [S/m].
    scattering_coefficient : float or torch.Tensor, default ``0.0``
        Scattering coefficient :math:`S \in [0, 1]`.
    xpd_coefficient : float or torch.Tensor, default ``0.0``
        Cross-polarization discrimination coefficient :math:`K_x \in [0, 1]`.
    scattering_pattern : str or ScatteringPattern, default ``"lambertian"``
        Registered scattering pattern name or :class:`ScatteringPattern` instance.
    frequency_update_callback : Callable, optional
        Callback ``f(frequency) -> (relative_permittivity, conductivity)``.
    color : Tuple[float, float, float], optional
        RGB display color in ``[0, 1]``.
    is_placeholder : bool, default ``False``
        Whether this material is a placeholder.
    dtype : torch.dtype, default ``torch.float32``
        Floating-point dtype for material parameters.
    device : torch.device or str, optional
        Device for material parameters.
    **kwargs
        Additional keyword arguments forwarded to the scattering pattern factory.
    """

    def __init__(
        self,
        name: str | None = None,
        thickness: float | torch.Tensor | None = DEFAULT_THICKNESS,
        relative_permittivity: float | torch.Tensor = 1.0,
        conductivity: float | torch.Tensor = 0.0,
        scattering_coefficient: float | torch.Tensor = 0.0,
        xpd_coefficient: float | torch.Tensor = 0.0,
        scattering_pattern: str | ScatteringPattern = "lambertian",
        frequency_update_callback: Callable[[Any], Tuple[Any, Any]] | None = None,
        color: Tuple[float, float, float] | None = None,
        is_placeholder: bool = False,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            name=name,
            frequency_update_callback=None,
            color=color,
            is_placeholder=is_placeholder,
            dtype=dtype,
            device=device,
        )

        if thickness is None:
            thickness = DEFAULT_THICKNESS

        self.relative_permittivity = relative_permittivity
        self.conductivity = conductivity
        self.thickness = thickness
        self.scattering_coefficient = scattering_coefficient
        self.xpd_coefficient = xpd_coefficient

        if isinstance(scattering_pattern, ScatteringPattern):
            sp = scattering_pattern.to(device=self._device, dtype=self._dtype)
        else:
            factory = scattering_pattern_registry.get(scattering_pattern)
            sp = factory(dtype=self._dtype, device=self._device, **kwargs)
        self.add_module("_scattering_pattern", sp)

        self._last_callback_freq: float | None = None
        self.frequency_update_callback = frequency_update_callback

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "scattering_pattern":
            if not isinstance(value, ScatteringPattern):
                raise ValueError("Not an instance of ScatteringPattern")
            self.add_module("_scattering_pattern", value)
            return
        super().__setattr__(name, value)

    def _set_scalar_param(
        self,
        attr_name: str,
        value: float | torch.Tensor,
        *,
        min_val: float | None = None,
        max_val: float | None = None,
        error_msg: str = "",
    ) -> None:
        if isinstance(value, torch.Tensor):
            t = value.to(device=self._device, dtype=self._dtype)
        else:
            t = torch.tensor(float(value), dtype=self._dtype, device=self._device)

        with torch.no_grad():
            if min_val is not None and torch.any(t < min_val):
                raise ValueError(error_msg)
            if max_val is not None and torch.any(t > max_val):
                raise ValueError(error_msg)

        if isinstance(value, torch.Tensor) and value.grad_fn is not None:
            # Non-leaf tensor: preserve autograd graph rather than wrapping in Parameter.
            self._parameters.pop(attr_name, None)
            object.__setattr__(self, attr_name, t)
        else:
            req_grad = value.requires_grad if isinstance(value, torch.Tensor) else True
            setattr(self, attr_name, nn.Parameter(t, requires_grad=req_grad))

    @RadioMaterialBase.scene.setter
    def scene(self, scene: Any) -> None:
        RadioMaterialBase.scene.fset(self, scene)
        self.frequency_update()

    @property
    def relative_permittivity(self) -> torch.Tensor:
        r"""Real part of the relative permittivity :math:`\varepsilon_r \ge 1`."""
        return self._eta_r

    @relative_permittivity.setter
    def relative_permittivity(self, eta_r: float | torch.Tensor) -> None:
        self._set_scalar_param(
            "_eta_r",
            eta_r,
            min_val=1.0,
            error_msg="Real part of the relative permittivity must be greater or equal to 1",
        )

    @property
    def conductivity(self) -> torch.Tensor:
        r"""Conductivity :math:`\sigma \ge 0` [S/m]."""
        return self._sigma

    @conductivity.setter
    def conductivity(self, sigma: float | torch.Tensor) -> None:
        self._set_scalar_param(
            "_sigma",
            sigma,
            min_val=0.0,
            error_msg="The conductivity must be greater or equal to 0",
        )

    @property
    def thickness(self) -> torch.Tensor:
        r"""Slab thickness :math:`d \ge 0` [m]."""
        return self._d

    @thickness.setter
    def thickness(self, d: float | torch.Tensor) -> None:
        self._set_scalar_param(
            "_d",
            d,
            min_val=0.0,
            error_msg="The material thickness must be greater or equal to 0",
        )

    @property
    def scattering_coefficient(self) -> torch.Tensor:
        r"""Scattering coefficient :math:`S \in [0, 1]`."""
        return self._s

    @scattering_coefficient.setter
    def scattering_coefficient(self, s: float | torch.Tensor) -> None:
        self._set_scalar_param(
            "_s",
            s,
            min_val=0.0,
            max_val=1.0,
            error_msg="Scattering coefficient must be in range [0,1]",
        )

    @property
    def xpd_coefficient(self) -> torch.Tensor:
        r"""Cross-polarization discrimination coefficient :math:`K_x \in [0, 1]`."""
        return self._kx

    @xpd_coefficient.setter
    def xpd_coefficient(self, kx: float | torch.Tensor) -> None:
        self._set_scalar_param(
            "_kx",
            kx,
            min_val=0.0,
            max_val=1.0,
            error_msg="XPD coefficient must be in the range [0,1]",
        )

    @property
    def scattering_pattern(self) -> ScatteringPattern:
        """Scattering pattern used for diffuse reflection."""
        return self._scattering_pattern

    @scattering_pattern.setter
    def scattering_pattern(self, sp: ScatteringPattern) -> None:
        if not isinstance(sp, ScatteringPattern):
            raise ValueError("Not an instance of ScatteringPattern")
        self.add_module("_scattering_pattern", sp)

    def frequency_update(self, frequency: float | torch.Tensor | None = None) -> None:
        """Update material parameters via ``frequency_update_callback``."""
        if self._frequency_update_callback is None:
            return
        if frequency is None:
            if self.scene is None:
                return
            frequency = self.scene.frequency

        if not isinstance(frequency, torch.Tensor):
            f_val = float(frequency)
            if self._last_callback_freq == f_val:
                return
            eta_r, sigma = self._frequency_update_callback(f_val)
            self.relative_permittivity = eta_r
            self.conductivity = sigma
            self._last_callback_freq = f_val
            return

        self._last_callback_freq = None
        eta_r, sigma = self._frequency_update_callback(frequency)
        self.relative_permittivity = eta_r
        self.conductivity = sigma

    def _resolve_frequency(
        self,
        frequency: float | torch.Tensor | None,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if frequency is None:
            if self.scene is not None:
                frequency = self.scene.frequency
            else:
                frequency = DEFAULT_FREQUENCY
        if isinstance(frequency, torch.Tensor):
            return frequency.to(device=device, dtype=dtype)
        return torch.tensor(float(frequency), dtype=dtype, device=device)

    def complex_relative_permittivity(
        self,
        frequency: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Compute the complex relative permittivity :math:`\eta(f)`.

        If ``frequency_update_callback`` is set and ``frequency`` is provided,
        the material parameters are updated for ``frequency`` before computing
        :math:`\eta`.

        Parameters
        ----------
        frequency : float or torch.Tensor, optional
            Carrier frequency [Hz]. Defaults to ``scene.frequency`` if attached
            to a scene, else ``3.5e9`` Hz.

        Returns
        -------
        torch.Tensor
            Complex-valued relative permittivity :math:`\varepsilon_r - j \sigma / (2\pi f \varepsilon_0)`.
        """
        if frequency is not None and self._frequency_update_callback is not None:
            self.frequency_update(frequency)
        f = self._resolve_frequency(
            frequency, dtype=self._eta_r.dtype, device=self._eta_r.device
        )
        omega = 2.0 * math.pi * f
        return complex_relative_permittivity(self._eta_r, self._sigma, omega)

    def _prepare_geometry(
        self,
        k_i: torch.Tensor,
        n_hat: torch.Tensor,
        to_world: torch.Tensor | None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dtype = self._eta_r.dtype
        device = self._eta_r.device

        ki_w = (
            k_i.to(device=device, dtype=dtype)
            if isinstance(k_i, torch.Tensor)
            else torch.as_tensor(k_i, dtype=dtype, device=device)
        )
        n_w = (
            n_hat.to(device=device, dtype=dtype)
            if isinstance(n_hat, torch.Tensor)
            else torch.as_tensor(n_hat, dtype=dtype, device=device)
        )
        ki_w, n_w = torch.broadcast_tensors(ki_w, n_w)

        if to_world is None:
            tw = _frame_from_normal(n_w)
        else:
            tw = (
                to_world.to(device=device, dtype=dtype)
                if isinstance(to_world, torch.Tensor)
                else torch.as_tensor(to_world, dtype=dtype, device=device)
            )
            batch_shape = torch.broadcast_shapes(ki_w.shape[:-1], tw.shape[:-2])
            ki_w = ki_w.expand(*batch_shape, 3)
            n_w = n_w.expand(*batch_shape, 3)
            tw = tw.expand(*batch_shape, 3, 3)

        ki_local = torch.einsum("...ji,...j->...i", tw, ki_w)
        cos_theta_i = -ki_local[..., 2]
        return ki_w, ki_local, tw, cos_theta_i

    def _xpd_matrix(self) -> torch.Tensor:
        """Build the 2x2 real-valued XPD polarization rotation matrix."""
        a = torch.sqrt(torch.clamp(1.0 - self._kx, min=0.0))
        b = torch.sqrt(torch.clamp(self._kx, min=0.0))
        row0 = torch.stack([a, -b], dim=-1)
        row1 = torch.stack([b, a], dim=-1)
        return torch.stack([row0, row1], dim=-2)

    def eval_reflection(
        self,
        k_i: torch.Tensor,
        n_hat: torch.Tensor,
        frequency: float | torch.Tensor | None = None,
        *,
        to_world: torch.Tensor | None = None,
        apply_scattering_reduction: bool = True,
    ) -> torch.Tensor:
        r"""Evaluate the 4x4 real-valued specular reflection Jones matrix in the
        world implicit basis.

        Parameters
        ----------
        k_i : torch.Tensor, shape ``(..., 3)``
            Unit incident wave propagation direction in world coordinates.
        n_hat : torch.Tensor, shape ``(..., 3)``
            Unit surface normal in world coordinates.
        frequency : float or torch.Tensor, optional
            Carrier frequency [Hz].
        to_world : torch.Tensor, shape ``(..., 3, 3)``, optional
            Explicit local-to-world rotation matrix whose columns are
            ``[s, t, n_hat]``. If ``None``, constructed deterministically from ``n_hat``.
        apply_scattering_reduction : bool, default ``True``
            Whether to multiply by the rough-surface reduction factor
            :math:`\sqrt{1 - S^2}` (matches ``RadioMaterial.eval``).

        Returns
        -------
        torch.Tensor, shape ``(..., 4, 4)``
            Real-valued 4x4 Jones matrix.
        """
        _, ki_local, tw, cos_theta_i = self._prepare_geometry(k_i, n_hat, to_world)
        eta = self.complex_relative_permittivity(frequency)
        f = self._resolve_frequency(
            frequency, dtype=self._eta_r.dtype, device=self._eta_r.device
        )
        wavelength = speed_of_light / f

        r_te, r_tm, _, _ = itu_coefficients_single_layer_slab(
            cos_theta_i, eta, self._d, wavelength
        )

        # Specularly reflected direction in local frame: (ki.x, ki.y, -ki.z)
        ko_local = torch.stack(
            [ki_local[..., 0], ki_local[..., 1], -ki_local[..., 2]], dim=-1
        )
        jones = jones_matrix_to_world_implicit(r_te, r_tm, tw, ki_local, ko_local)
        if apply_scattering_reduction:
            reduction = torch.sqrt(torch.clamp(1.0 - self._s * self._s, min=0.0))
            jones = jones * reduction
        return jones

    def eval_refraction(
        self,
        k_i: torch.Tensor,
        n_hat: torch.Tensor,
        frequency: float | torch.Tensor | None = None,
        *,
        to_world: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""Evaluate the 4x4 real-valued refraction (transmission) Jones matrix
        in the world implicit basis.

        Parameters
        ----------
        k_i : torch.Tensor, shape ``(..., 3)``
            Unit incident wave propagation direction in world coordinates.
        n_hat : torch.Tensor, shape ``(..., 3)``
            Unit surface normal in world coordinates.
        frequency : float or torch.Tensor, optional
            Carrier frequency [Hz].
        to_world : torch.Tensor, shape ``(..., 3, 3)``, optional
            Explicit local-to-world rotation matrix ``[s, t, n_hat]``.

        Returns
        -------
        torch.Tensor, shape ``(..., 4, 4)``
            Real-valued 4x4 Jones matrix.
        """
        _, ki_local, tw, cos_theta_i = self._prepare_geometry(k_i, n_hat, to_world)
        eta = self.complex_relative_permittivity(frequency)
        f = self._resolve_frequency(
            frequency, dtype=self._eta_r.dtype, device=self._eta_r.device
        )
        wavelength = speed_of_light / f

        _, _, t_te, t_tm = itu_coefficients_single_layer_slab(
            cos_theta_i, eta, self._d, wavelength
        )
        return jones_matrix_to_world_implicit(t_te, t_tm, tw, ki_local, ki_local)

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
        r"""Evaluate the 4x4 real-valued diffuse reflection Jones matrix in the
        world implicit basis.

        Matches ``RadioMaterial.eval()`` for ``InteractionType.DIFFUSE`` in
        Sionna RT 2.2.1.

        Parameters
        ----------
        k_i : torch.Tensor, shape ``(..., 3)``
            Unit incident wave propagation direction in world coordinates.
        k_s : torch.Tensor, shape ``(..., 3)``
            Unit scattered wave propagation direction in world coordinates.
        n_hat : torch.Tensor, shape ``(..., 3)``
            Unit surface normal in world coordinates.
        e_i : torch.Tensor, shape ``(..., 4)`` or complex ``(..., 2)``
            Incident field Jones vector in the world implicit basis. If real,
            ordered as ``[Re(E_s), Re(E_p), Im(E_s), Im(E_p)]``.
        solid_angle : float or torch.Tensor
            Solid angle of the incident ray tube [sr].
        frequency : float or torch.Tensor, optional
            Carrier frequency [Hz].
        to_world : torch.Tensor, shape ``(..., 3, 3)``, optional
            Explicit local-to-world rotation matrix ``[s, t, n_hat]``.

        Returns
        -------
        torch.Tensor, shape ``(..., 4, 4)``
            Real-valued 4x4 Jones matrix.
        """
        dtype = self._eta_r.dtype
        device = self._eta_r.device

        ki_w, ki_local, tw, _ = self._prepare_geometry(k_i, n_hat, to_world)
        ks_w = (
            k_s.to(device=device, dtype=dtype)
            if isinstance(k_s, torch.Tensor)
            else torch.as_tensor(k_s, dtype=dtype, device=device)
        )
        ki_w, ks_w = torch.broadcast_tensors(ki_w, ks_w)
        n_w = tw[..., :, 2]

        # Convert incident Jones vector to real (..., 4)
        if isinstance(e_i, torch.Tensor) and e_i.is_complex():
            ei = torch.cat([e_i.real, e_i.imag], dim=-1).to(device=device, dtype=dtype)
        elif isinstance(e_i, torch.Tensor):
            ei = e_i.to(device=device, dtype=dtype)
        else:
            ei = torch.as_tensor(e_i, dtype=dtype, device=device)

        sa = (
            solid_angle.to(device=device, dtype=dtype)
            if isinstance(solid_angle, torch.Tensor)
            else torch.tensor(float(solid_angle), dtype=dtype, device=device)
        )

        # Unreduced specular reflection matrix (used to compute gamma)
        spec_mat = self.eval_reflection(
            ki_w,
            n_w,
            frequency=frequency,
            to_world=tw,
            apply_scattering_reduction=False,
        )

        er_spec = torch.einsum("...ij,...j->...i", spec_mat, ei)
        er_norm = torch.linalg.norm(er_spec, dim=-1)
        ei_norm = torch.linalg.norm(ei, dim=-1)
        safe_ei_norm = torch.where(ei_norm > 0.0, ei_norm, torch.ones_like(ei_norm))
        gamma = torch.where(ei_norm > 0.0, er_norm / safe_ei_norm, torch.zeros_like(ei_norm))

        # Scattering pattern in local coordinates (equivalent to world with n_hat)
        ko_local = torch.einsum("...ji,...j->...i", tw, ks_w)
        fs = self._scattering_pattern.eval(ki_local, ko_local)

        # Basis rotations between implicit basis and spherical (theta_hat, phi_hat)
        theta_i, phi_i = theta_phi_from_unit_vec(ki_w)
        theta_o, phi_o = theta_phi_from_unit_vec(ks_w)
        w_in = jones_matrix_rotator(
            ki_w, implicit_basis_vector(ki_w), theta_hat(theta_i, phi_i)
        )
        w_out = jones_matrix_rotator(
            ks_w, theta_hat(theta_o, phi_o), implicit_basis_vector(ks_w)
        )

        m = w_out @ self._xpd_matrix() @ w_in
        zeros_2x2 = torch.zeros_like(m)
        block = jones_matrix_from_real_imag(m, zeros_2x2)

        fs_sa = torch.clamp(fs * sa, min=0.0)
        scale = self._s * torch.sqrt(fs_sa) * gamma
        return scale.unsqueeze(-1).unsqueeze(-1) * block

    def to_string(self) -> str:
        return (
            f"RadioMaterial eta_r={self._eta_r.item():.3f}\n"
            f"              sigma={self._sigma.item():.3f}\n"
            f"              thickness={self._d.item():.3f}\n"
            f"              scattering_coefficient={self._s.item():.3f}\n"
            f"              xpd_coefficient={self._kx.item():.3f}"
        )

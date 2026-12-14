#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Classes and functions related to antenna patterns.

Ported from ``sionna/rt/antenna_pattern.py`` (Sionna RT 2.2.1).
"""

from __future__ import annotations

from abc import ABC
import inspect
import math
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch

from .constants import PI
from .utils.geometry import theta_hat, theta_phi_from_unit_vec
from .utils.jones import (
    implicit_basis_vector,
    jones_matrix_rotator,
    jones_matrix_rotator_flip_forward,
    to_world_jones_rotator,
)
from .utils.misc import _as_float_tensor, _complex_dtype_for, isclose

###################################################
# Polarizations
###################################################

polarization_registry: Dict[str, List[float]] = {
    "V": [0.0],
    "H": [PI / 2.0],
    "VH": [0.0, PI / 2.0],
    "cross": [-PI / 4.0, PI / 4.0],
}


def register_polarization(name: str, slant_angles: List[float]) -> None:
    """Registers a new polarization defined by one or two slant angles [rad]."""
    if not isinstance(slant_angles, list):
        raise ValueError("`slant_angles` must be a list")
    if len(slant_angles) not in (1, 2):
        raise ValueError("`slant_angles` must be a list of length one or two")
    for slant_angle in slant_angles:
        if not isinstance(slant_angle, (float, int)):
            raise ValueError("Each slant angle must be a float")
    polarization_registry[name] = [float(a) for a in slant_angles]


###################################################
# Polarization models
###################################################


def polarization_model_tr38901_1(
    c_theta_tilde: torch.Tensor,
    theta: torch.Tensor,
    phi: torch.Tensor,
    slant_angle: torch.Tensor | float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Model-1 for polarized antennas from 3GPP TR 38.901 Eq. (7.3-3)."""
    theta = _as_float_tensor(theta)
    phi = _as_float_tensor(phi, dtype=theta.dtype, device=theta.device)
    slant = _as_float_tensor(slant_angle, dtype=theta.dtype, device=theta.device)

    sin_slant, cos_slant = torch.sin(slant), torch.cos(slant)
    sin_theta, cos_theta = torch.sin(theta), torch.cos(theta)
    sin_phi, cos_phi = torch.sin(phi), torch.cos(phi)

    sin_psi = sin_slant * cos_phi
    cos_psi = cos_slant * sin_theta + sin_slant * sin_phi * cos_theta
    inner = cos_slant * cos_theta - sin_slant * sin_phi * sin_theta
    norm = torch.sqrt((1.0 - inner * inner).clamp_min(0.0))
    safe_norm = torch.where(isclose(norm, 0.0, atol=1e-5), torch.ones_like(norm), norm)
    inv_norm = torch.where(isclose(norm, 0.0, atol=1e-5), torch.ones_like(norm), 1.0 / safe_norm)

    sin_psi = sin_psi * inv_norm
    cos_psi = cos_psi * inv_norm
    c_theta = cos_psi * c_theta_tilde
    c_phi = sin_psi * c_theta_tilde
    return c_theta, c_phi


def polarization_model_tr38901_2(
    c_theta_tilde: torch.Tensor,
    theta: torch.Tensor,
    phi: torch.Tensor,
    slant_angle: torch.Tensor | float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Model-2 for polarized antennas from 3GPP TR 38.901 Eq. (7.3-4/5)."""
    dtype = c_theta_tilde.real.dtype if c_theta_tilde.is_complex() else c_theta_tilde.dtype
    slant = _as_float_tensor(slant_angle, dtype=dtype, device=c_theta_tilde.device)
    sin_slant = torch.sin(slant)
    cos_slant = torch.cos(slant)
    c_theta = cos_slant * c_theta_tilde
    c_phi = sin_slant * c_theta_tilde
    return c_theta, c_phi


#: Aliases matching Sionna's polarization model names
polarization_model_1 = polarization_model_tr38901_1
polarization_model_2 = polarization_model_tr38901_2

polarization_model_registry: Dict[str | int, Callable] = {
    "tr38901_1": polarization_model_tr38901_1,
    "tr38901_2": polarization_model_tr38901_2,
    1: polarization_model_tr38901_1,
    2: polarization_model_tr38901_2,
}


def register_polarization_model(name: str, model: Callable) -> None:
    """Registers a new polarization model."""
    if not callable(model):
        raise ValueError("`model` must be a callable")
    if len(inspect.signature(model).parameters) != 4:
        raise ValueError("`model` must take four arguments")
    polarization_model_registry[name] = model


###################################################
# Vertically polarized antenna pattern functions
###################################################


def v_iso_pattern(theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Vertically polarized isotropic antenna pattern."""
    theta = _as_float_tensor(theta)
    phi = _as_float_tensor(phi, dtype=theta.dtype, device=theta.device)
    theta, _ = torch.broadcast_tensors(theta, phi)
    c_theta = torch.ones_like(theta)
    return torch.complex(c_theta, torch.zeros_like(c_theta))


def v_dipole_pattern(theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Vertically polarized short dipole antenna pattern (Balanis Eq. 4-26a)."""
    theta = _as_float_tensor(theta)
    phi = _as_float_tensor(phi, dtype=theta.dtype, device=theta.device)
    theta, _ = torch.broadcast_tensors(theta, phi)
    k = math.sqrt(1.5)
    c_theta = torch.abs(k * torch.sin(theta))
    return torch.complex(c_theta, torch.zeros_like(c_theta))


def v_hw_dipole_pattern(theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Vertically polarized half-wavelength dipole antenna pattern (Balanis Eq. 4-84)."""
    theta = _as_float_tensor(theta)
    phi = _as_float_tensor(phi, dtype=theta.dtype, device=theta.device)
    theta, _ = torch.broadcast_tensors(theta, phi)
    k = math.sqrt(1.643)
    sin_theta = torch.sin(theta)
    near_zero = isclose(sin_theta, 0.0, atol=1e-5)
    safe_sin = torch.where(near_zero, torch.ones_like(sin_theta), sin_theta)
    inv_sin_theta = torch.where(near_zero, torch.ones_like(sin_theta), 1.0 / safe_sin)
    c_theta = torch.abs(k * torch.cos((PI / 2.0) * torch.cos(theta)) * inv_sin_theta)
    return torch.complex(c_theta, torch.zeros_like(c_theta))


def v_tr38901_pattern(theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """Vertically polarized 3GPP TR 38.901 (Table 7.3-1) antenna pattern."""
    theta = _as_float_tensor(theta)
    phi = _as_float_tensor(phi, dtype=theta.dtype, device=theta.device)
    theta, phi = torch.broadcast_tensors(theta, phi)

    # Wrap phi to [-PI, PI]
    phi = phi + PI
    phi = phi - torch.floor(phi / (2.0 * PI)) * (2.0 * PI)
    phi = phi - PI

    theta_3db = phi_3db = 65.0 / 180.0 * PI
    a_max = sla_v = 30.0
    g_e_max = 8.0

    a_v = -torch.clamp(12.0 * ((theta - PI / 2.0) / theta_3db) ** 2, max=sla_v)
    a_h = -torch.clamp(12.0 * (phi / phi_3db) ** 2, max=a_max)
    a_db = -torch.clamp(-(a_v + a_h), max=a_max) + g_e_max
    a = torch.pow(10.0, a_db / 10.0)
    c_theta = torch.sqrt(a)
    return torch.complex(c_theta, torch.zeros_like(c_theta))


###################################################
# Antenna patterns
###################################################


class AntennaPattern(ABC):
    """Abstract base class for single- or dual-polarized antenna patterns."""

    def __getitem__(self, index: int):
        return self.patterns[index]

    @property
    def patterns(self) -> List[Callable]:
        """List of 1 or 2 antenna pattern callables."""
        return self._patterns

    @patterns.setter
    def patterns(self, v: List[Callable]) -> None:
        if not isinstance(v, list):
            raise ValueError("`patterns` must be a list")
        if not 1 <= len(v) <= 2:
            raise ValueError("`patterns` must be a list of length 1 or 2")
        for p in v:
            if not callable(p):
                raise ValueError("Each pattern must be a callable")
        self._patterns = v

    def compute_gain(
        self,
        polarization_direction: int = 0,
        num_samples: int = 1000,
        verbose: bool = True,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes directivity ``D``, gain ``G``, and radiation efficiency ``eta_rad = G / D``."""
        pattern = self[polarization_direction]

        theta = torch.arange(num_samples, dtype=dtype, device=device) * (PI / num_samples)
        phi = -PI + torch.arange(2 * num_samples, dtype=dtype, device=device) * (
            2.0 * PI / (2 * num_samples)
        )
        theta_grid, phi_grid = torch.meshgrid(theta, phi, indexing="ij")

        c_theta, c_phi = pattern(theta_grid, phi_grid)
        g = torch.abs(c_theta) ** 2 + torch.abs(c_phi) ** 2
        g_max = torch.max(g)

        dtheta = theta[1] - theta[0]
        dphi = phi[1] - phi[0]
        eta_rad = torch.sum(g * torch.sin(theta_grid) * dtheta * dphi) / (4.0 * PI)
        d = g_max / eta_rad

        if verbose:
            print(f"Directivity [dB]: {10.0 * math.log10(float(d.item())):.3f}")
            print(f"Gain [dB]: {10.0 * math.log10(float(g_max.item())):.3f}")
            print(f"Efficiency [%]: {float(eta_rad.item()) * 100.0:.3f}")

        return d, g_max, eta_rad

    def show(self, polarization_direction: int = 0):
        """Visualizes vertical cut, horizontal cut, and 3D radiation pattern (requires matplotlib)."""
        import matplotlib.pyplot as plt
        from matplotlib import cm

        pattern = self[polarization_direction]

        # Vertical cut
        theta = torch.linspace(0.0, PI, 1000, dtype=torch.float32)
        phi = torch.zeros(1000, dtype=torch.float32)
        c_theta, c_phi = [c.detach().cpu().numpy() for c in pattern(theta, phi)]
        g = np.abs(c_theta) ** 2 + np.abs(c_phi) ** 2
        g = np.where(g == 0.0, 1e-12, g)
        g_db = 10.0 * np.log10(g)
        g_db_max, g_db_min = float(np.max(g_db)), float(np.min(g_db))
        g_db_min = -30.0 if g_db_min == g_db_max else max(-60.0, g_db_min)

        fig_v = plt.figure()
        plt.polar(theta.numpy(), g_db)
        fig_v.axes[0].set_rmin(g_db_min)
        fig_v.axes[0].set_rmax(g_db_max + 3.0)
        fig_v.axes[0].set_theta_zero_location("N")
        fig_v.axes[0].set_theta_direction(-1)
        plt.title(r"Vertical cut of the radiation pattern $G(\theta,0)$")

        # Horizontal cut
        theta = torch.full((1000,), PI / 2.0, dtype=torch.float32)
        phi = torch.linspace(-PI, PI, 1000, dtype=torch.float32)
        c_theta, c_phi = [c.detach().cpu().numpy() for c in pattern(theta, phi)]
        g = np.abs(c_theta) ** 2 + np.abs(c_phi) ** 2
        g = np.where(g == 0.0, 1e-12, g)
        g_db = 10.0 * np.log10(g)
        g_db_max, g_db_min = float(np.max(g_db)), float(np.min(g_db))
        g_db_min = -30.0 if (g_db_max - g_db_min) < 0.1 else max(-60.0, g_db_min)

        fig_h = plt.figure()
        plt.polar(phi.numpy(), g_db)
        fig_h.axes[0].set_rmin(g_db_min)
        fig_h.axes[0].set_rmax(g_db_max + 3.0)
        fig_h.axes[0].set_theta_zero_location("E")
        plt.title(r"Horizontal cut of the radiation pattern $G(\pi/2,\varphi)$")

        # 3D visualization
        n = 100
        theta_1d = torch.arange(n, dtype=torch.float32) * (PI / n)
        phi_1d = -PI + torch.arange(n, dtype=torch.float32) * (2.0 * PI / n)
        theta_grid, phi_grid = torch.meshgrid(theta_1d, phi_1d, indexing="ij")
        c_theta, c_phi = [c.detach().cpu().numpy() for c in pattern(theta_grid, phi_grid)]
        theta_np = theta_grid.numpy()
        phi_np = phi_grid.numpy()
        g = np.abs(c_theta) ** 2 + np.abs(c_phi) ** 2
        x = g * np.sin(theta_np) * np.cos(phi_np)
        y = g * np.sin(theta_np) * np.sin(phi_np)
        z = g * np.cos(theta_np)
        g_db = 10.0 * np.log10(np.maximum(g, 1e-5))
        g_db_min, g_db_max = float(np.min(g_db)), float(np.max(g_db))

        def _norm(val, vmax, vmin):
            lin = 10.0 ** (val / 10.0)
            lin_max = 10.0 ** (vmax / 10.0)
            lin_min = 10.0 ** (vmin / 10.0)
            if lin_min == lin_max:
                return np.ones_like(lin)
            return (lin - lin_min) / abs(lin_max - lin_min)

        fig_3d = plt.figure()
        ax = fig_3d.add_subplot(1, 1, 1, projection="3d")
        ax.plot_surface(
            x,
            y,
            z,
            rstride=1,
            cstride=1,
            linewidth=0,
            antialiased=False,
            alpha=0.7,
            facecolors=cm.turbo(_norm(g_db, g_db_max, g_db_min)),
        )
        sm = cm.ScalarMappable(cmap=plt.cm.turbo)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, orientation="vertical", location="right", shrink=0.7, pad=0.15)
        ticks = cbar.ax.get_yticks()
        labels = [f"{g_db_min + t * (g_db_max - g_db_min):.2f} dB" for t in ticks]
        cbar.ax.set_yticks(ticks)
        cbar.ax.set_yticklabels(labels)
        ax.view_init(elev=30.0, azim=-45.0)
        plt.xlabel("x")
        plt.ylabel("y")
        ax.set_zlabel("z")
        plt.suptitle(r"3D visualization of the radiation pattern $G(\theta,\varphi)$")

        return fig_v, fig_h, fig_3d


class PolarizedAntennaPattern(AntennaPattern):
    """Transforms a vertically polarized pattern into a single- or dual-polarized pattern."""

    def __init__(
        self,
        *,
        v_pattern: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        polarization: str = "V",
        polarization_model: str | int = "tr38901_2",
    ):
        super().__init__()
        if polarization not in polarization_registry:
            raise ValueError(
                f"Unknown polarization '{polarization}'. "
                f"Registered: {list(polarization_registry.keys())}"
            )
        if polarization_model not in polarization_model_registry:
            raise ValueError(
                f"Unknown polarization_model '{polarization_model}'. "
                f"Registered: {list(polarization_model_registry.keys())}"
            )
        self.v_pattern = v_pattern
        self.polarization = polarization
        self.polarization_model = polarization_model
        apply_pol = polarization_model_registry[polarization_model]
        slant_angles = polarization_registry[polarization]
        patterns = []
        for slant_angle in slant_angles:
            def _make_closure(angle: float):
                def _f(theta: torch.Tensor, phi: torch.Tensor):
                    return apply_pol(v_pattern(theta, phi), theta, phi, angle)
                return _f
            patterns.append(_make_closure(slant_angle))
        self.patterns = patterns


class IsoPattern(PolarizedAntennaPattern):
    """Isotropic polarized antenna pattern."""

    def __init__(
        self,
        polarization: str = "V",
        polarization_model: str | int = "tr38901_2",
    ):
        super().__init__(
            v_pattern=v_iso_pattern,
            polarization=polarization,
            polarization_model=polarization_model,
        )


class DipolePattern(PolarizedAntennaPattern):
    """Short dipole polarized antenna pattern."""

    def __init__(
        self,
        polarization: str = "V",
        polarization_model: str | int = "tr38901_2",
    ):
        super().__init__(
            v_pattern=v_dipole_pattern,
            polarization=polarization,
            polarization_model=polarization_model,
        )


class HW_DipolePattern(PolarizedAntennaPattern):
    """Half-wavelength dipole polarized antenna pattern."""

    def __init__(
        self,
        polarization: str = "V",
        polarization_model: str | int = "tr38901_2",
    ):
        super().__init__(
            v_pattern=v_hw_dipole_pattern,
            polarization=polarization,
            polarization_model=polarization_model,
        )


class TR38901Pattern(PolarizedAntennaPattern):
    """3GPP TR 38.901 polarized antenna pattern."""

    def __init__(
        self,
        polarization: str = "V",
        polarization_model: str | int = "tr38901_2",
    ):
        super().__init__(
            v_pattern=v_tr38901_pattern,
            polarization=polarization,
            polarization_model=polarization_model,
        )


antenna_pattern_registry: Dict[str, Callable[..., AntennaPattern]] = {
    "iso": IsoPattern,
    "dipole": DipolePattern,
    "hw_dipole": HW_DipolePattern,
    "tr38901": TR38901Pattern,
}


def register_antenna_pattern(
    name: str,
    pattern_factory: Callable[..., AntennaPattern],
) -> None:
    """Registers a new antenna pattern factory method."""
    antenna_pattern_registry[name] = pattern_factory


###################################################
# Utilities
###################################################


def complex2real_antenna_pattern(
    c_theta: torch.Tensor,
    c_phi: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Converts complex ``(c_theta, c_phi)`` to real/imag 2D vectors ``(..., 2)``."""
    c_real = torch.stack([c_theta.real, c_phi.real], dim=-1)
    c_imag = torch.stack([c_theta.imag, c_phi.imag], dim=-1)
    return c_real, c_imag


def antenna_pattern_to_world_implicit(
    pattern: Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
    to_world: torch.Tensor,
    k_world: torch.Tensor,
    direction: str,
) -> torch.Tensor:
    """Evaluates an antenna pattern in the world implicit basis as a 4D real vector ``(..., 4)``."""
    to_world = _as_float_tensor(to_world)
    k_world = _as_float_tensor(k_world, dtype=to_world.dtype, device=to_world.device)
    to_local = to_world.transpose(-1, -2)

    k_local = torch.matmul(to_local, k_world.unsqueeze(-1)).squeeze(-1)
    theta_local, phi_local = theta_phi_from_unit_vec(k_local)

    c_theta, c_phi = pattern(theta_local, phi_local)
    f_real, f_imag = complex2real_antenna_pattern(c_theta, c_phi)

    # Direct single-step rotation from local theta_hat (transformed to world)
    # to the world implicit basis of `k_world` (equivalent to
    # `to_world_jones_rotator @ rot_to_local_implicit` with 3x fewer trig ops).
    s_current = torch.matmul(
        to_world, theta_hat(theta_local, phi_local).unsqueeze(-1)
    ).squeeze(-1)
    s_world = implicit_basis_vector(k_world)
    rotator = jones_matrix_rotator(k_world, s_current, s_world)

    if direction == "in":
        s_flip = implicit_basis_vector(-k_world)
        a = (s_world * s_flip).sum(dim=-1)
        # Multiply diag(a, -a) on the left of rotator: row 0 *= a, row 1 *= -a
        a_col = a.unsqueeze(-1)
        rotator = torch.stack([rotator[..., 0, :] * a_col, -rotator[..., 1, :] * a_col], dim=-2)
    elif direction != "out":
        raise ValueError('`direction` must be either "in" or "out"')

    f_real = torch.matmul(rotator, f_real.unsqueeze(-1)).squeeze(-1)
    f_imag = torch.matmul(rotator, f_imag.unsqueeze(-1)).squeeze(-1)
    return torch.cat([f_real, f_imag], dim=-1)

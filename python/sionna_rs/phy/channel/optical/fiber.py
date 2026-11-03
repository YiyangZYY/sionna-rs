"""Optical fibre propagation by the split-step Fourier method (SSFM).

Follows `SSFM` in Sionna 2.2.1's `sionna/phy/channel/optical/fiber.py` (kind
a, plain PyTorch). It solves the nonlinear Schroedinger equation, or with
`with_manakov` the Manakov equation for two polarisations, by alternating
linear steps (dispersion, attenuation or amplification, in the frequency
domain) and nonlinear steps (the Kerr phase, in the time domain), with
distributed ASE noise when the fibre is ideally amplified
(Agrawal, Nonlinear Fiber Optics, 2013).

The fixed-step solver is symmetric: half a linear step, `n_ssfm - 1` full
nonlinear-plus-linear steps, a last nonlinear step and half a linear step.
The `"adaptive"` solver sizes each step so that the nonlinear phase rotation
stays below `phase_inc`.

Units follow `t_norm` (1 ps by default): `beta_2` in ps^2/km, `length` in km,
`alpha` in 1/km, `gamma` in 1/(W km).
"""

import math

import torch
from torch import Tensor, nn

from sionna_rs.phy.channel.utils import time_frequency_vector
from sionna_rs.phy.constants import H

__all__ = ["SSFM"]


class SSFM(nn.Module):
    """Propagates `[..., n]` (or `[..., 2, n]` with Manakov) samples over a fibre span.

    :param alpha: attenuation coefficient [1/km].
    :param beta_2: group velocity dispersion [ps^2/km].
    :param f_c: carrier frequency [Hz].
    :param gamma: nonlinearity coefficient [1/(W km)].
    :param half_window_length: half the length of the Hamming edge window
        applied before every step; 0 for none.
    :param length: fibre length [km].
    :param n_ssfm: number of steps, or `"adaptive"`.
    :param n_sp: spontaneous emission factor of the distributed amplification.
    :param sample_duration: sample duration, in units of `t_norm`.
    :param t_norm: time normalisation [s].
    :param with_amplification: ideal distributed amplification, which also
        adds ASE noise.
    :param with_attenuation, with_dispersion, with_nonlinearity: switch the effects.
    :param with_manakov: two polarisations, on the second-to-last axis.
    :param phase_inc: largest nonlinear phase rotation per adaptive step [rad].
    :param dtype: complex dtype of the output.
    """

    def __init__(self, alpha: float = 0.046, beta_2: float = -21.67, f_c: float = 193.55e12,
                 gamma: float = 1.27, half_window_length: int = 0, length: float = 80.0,
                 n_ssfm: int | str = 1, n_sp: float = 1.0, sample_duration: float = 1.0,
                 t_norm: float = 1e-12, with_amplification: bool = False,
                 with_attenuation: bool = True, with_dispersion: bool = True,
                 with_manakov: bool = False, with_nonlinearity: bool = True,
                 phase_inc: float = 1e-4, dtype: torch.dtype = torch.complex64,
                 generator: torch.Generator | None = None):
        super().__init__()
        if n_ssfm != "adaptive" and not (isinstance(n_ssfm, int) and n_ssfm > 0):
            raise ValueError("n_ssfm must be a positive int or 'adaptive'")
        self.alpha, self.beta_2, self.gamma = float(alpha), float(beta_2), float(gamma)
        self.length, self.phase_inc = float(length), float(phase_inc)
        self.half_window_length = int(half_window_length)
        self.n_ssfm = n_ssfm
        self.sample_duration, self.t_norm = float(sample_duration), float(t_norm)
        self.with_amplification = with_amplification
        self.with_attenuation = with_attenuation
        self.with_dispersion = with_dispersion
        self.with_manakov = with_manakov
        self.with_nonlinearity = with_nonlinearity
        self._cdtype = dtype
        self._generator = generator
        # The ASE noise power the distributed amplification adds over the span.
        rho_n = H * float(f_c) * self.alpha * self.length * float(n_sp)
        self.p_n_ase = rho_n / self.sample_duration / self.t_norm
        if with_manakov:
            self.p_n_ase /= 2.0

    def _linear(self, q: Tensor, dz: Tensor, f: Tensor) -> Tensor:
        """Dispersion in the frequency domain, then attenuation or gain."""
        if self.with_dispersion:
            phase = -self.beta_2 / 2.0 * dz * (2.0 * math.pi * f) ** 2
            dispersion = torch.fft.fftshift(torch.polar(torch.ones_like(phase), phase), dim=-1)
            q = torch.fft.ifft(torch.fft.fft(q) * dispersion)
        if self.with_attenuation:
            q = q * torch.exp(-self.alpha / 2.0 * dz)
        if self.with_amplification:
            q = q * torch.exp(self.alpha / 2.0 * dz)
        return q

    def _nonlinear(self, q: Tensor, dz: Tensor) -> Tensor:
        """The Kerr phase rotation, `exp(-j gamma |q|^2 dz)` (8/9 of it for Manakov)."""
        if not self.with_nonlinearity:
            return q
        if self.with_manakov:
            phase = -8.0 / 9.0 * self.gamma * dz * (q.abs() ** 2).sum(dim=-2, keepdim=True)
        else:
            phase = -self.gamma * dz * q.abs() ** 2
        return q * torch.polar(torch.ones_like(phase), phase)

    def _noise(self, q: Tensor, dz: Tensor) -> Tensor:
        """The ASE noise of one step, its share of the span's noise power."""
        if not self.with_amplification:
            return q
        std = torch.sqrt(self.p_n_ase * dz / self.length / 2.0)
        real = q.real.dtype
        draw = lambda: torch.randn(q.shape, dtype=real, device=q.device,  # noqa: E731
                                   generator=self._generator)
        return q + torch.complex(draw(), draw()) * std

    def _window(self, n: int, device) -> Tensor | None:
        """Hamming tapers over the first and last `half_window_length` samples."""
        if self.half_window_length == 0:
            return None
        h = self.half_window_length
        hamming = torch.hamming_window(2 * h, dtype=self._cdtype.to_real(), device=device)
        return torch.cat([hamming[:h], torch.ones(n - 2 * h, dtype=hamming.dtype, device=device),
                          hamming[h:]])

    def forward(self, x: Tensor) -> Tensor:
        if self.with_manakov and (x.dim() < 2 or x.shape[-2] != 2):
            raise ValueError("with Manakov the second-to-last axis must be 2")
        q = x.to(self._cdtype)
        real = self._cdtype.to_real()
        _, f = time_frequency_vector(q.shape[-1], self.sample_duration, dtype=real,
                                     device=q.device)
        window = self._window(q.shape[-1], q.device)
        apply_window = (lambda v: v) if window is None else (lambda v: v * window)
        as_real = lambda v: torch.as_tensor(v, dtype=real, device=q.device)  # noqa: E731

        if self.n_ssfm == "adaptive":
            remaining = as_real(self.length)
            while remaining >= 1e-3:
                max_power = (q.abs() ** 2).max()
                dz = torch.minimum(self.phase_inc / self.gamma / max_power, remaining)
                q = self._noise(self._nonlinear(self._linear(apply_window(q), dz, f), dz), dz)
                remaining = remaining - dz
            return q

        dz = as_real(self.length / self.n_ssfm)
        q = self._linear(q, dz / 2.0, f)
        for _ in range(self.n_ssfm - 1):
            q = self._linear(self._noise(self._nonlinear(apply_window(q), dz), dz), dz, f)
        q = self._noise(self._nonlinear(q, dz), dz)
        return self._linear(q, dz / 2.0, f)

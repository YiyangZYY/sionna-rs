"""An erbium-doped fibre amplifier (EDFA) with ASE noise.

Follows `EDFA` in Sionna 2.2.1's `sionna/phy/channel/optical/edfa.py` (kind
a, plain PyTorch). The signal is amplified by the power gain `g` and gets
amplified spontaneous emission (ASE) noise, circularly symmetric Gaussian with
power `P_ASE = 2 n_sp (g - 1) h f_c / dt`, where the spontaneous emission
factor follows from the noise figure, `n_sp = f g / (2 (g - 1))`
(Essiambre et al., J. Lightw. Technol. 28(4), 2010). With dual polarisation
the noise power is split over the two.
"""

import torch
from torch import Tensor, nn

from sionna_rs.phy.constants import H

__all__ = ["EDFA"]


class EDFA(nn.Module):
    """Amplifies `[..., n]` (or `[..., 2, n]` with dual polarisation) samples.

    :param g: power gain (linear).
    :param f: noise figure (linear).
    :param f_c: carrier frequency [Hz].
    :param dt: sample duration [s].
    :param with_dual_polarization: the second-to-last axis holds two polarisations.
    :param dtype: complex dtype of the output.
    """

    def __init__(self, g: float = 4.0, f: float = 7.0, f_c: float = 193.55e12,
                 dt: float = 1e-12, with_dual_polarization: bool = False,
                 dtype: torch.dtype = torch.complex64, generator: torch.Generator | None = None):
        super().__init__()
        if not isinstance(with_dual_polarization, bool):
            raise TypeError("with_dual_polarization must be bool")
        self.g, self.f, self.f_c, self.dt = float(g), float(f), float(f_c), float(dt)
        self.with_dual_polarization = with_dual_polarization
        self._cdtype = dtype
        self._generator = generator
        # A unit gain adds no noise.
        self.n_sp = 0.0 if self.g == 1.0 else self.f / 2.0 * self.g / (self.g - 1.0)
        self.p_n_ase = 2.0 * self.n_sp * (self.g - 1.0) * H * self.f_c / self.dt  # [W]
        if with_dual_polarization:
            self.p_n_ase /= 2.0

    def forward(self, x: Tensor) -> Tensor:
        if self.with_dual_polarization and (x.dim() < 2 or x.shape[-2] != 2):
            raise ValueError("with dual polarisation the second-to-last axis must be 2")
        x = x.to(self._cdtype)
        real = self._cdtype.to_real()
        std = (self.p_n_ase / 2.0) ** 0.5  # Per real dimension.
        noise = torch.complex(
            torch.randn(x.shape, dtype=real, device=x.device, generator=self._generator),
            torch.randn(x.shape, dtype=real, device=x.device, generator=self._generator)) * std
        return x * self.g**0.5 + noise

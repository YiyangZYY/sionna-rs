"""OFDM frequency-domain demodulator with CP removal and timing-offset phase compensation.

Follows `OFDMDemodulator` in Sionna 2.2.1's `sionna/phy/ofdm/demodulator.py`
(kind a, plain PyTorch). Uses unitary (`norm="ortho"`) FFT matching Sionna's
`sionna.phy.signal.fft`.
"""

import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor, nn

__all__ = ["OFDMDemodulator"]


class OFDMDemodulator(nn.Module):
    """Converts a time-domain OFDM waveform `[..., N]` back to `[..., num_ofdm_symbols, fft_size]`.

    Removes the cyclic prefix of each symbol, applies a unitary FFT, removes
    the subcarrier phase ramp `exp(-j 2 pi k l_min / fft_size)` introduced by
    a nonpositive channel lag `l_min`, and shifts DC to the middle.
    """

    def __init__(self, fft_size: int, l_min: int = 0,
                 cyclic_prefix_length: int | Sequence[int] | np.ndarray | Tensor = 0,
                 dtype: torch.dtype = torch.complex64,
                 device: torch.device | str | None = None):
        super().__init__()
        if fft_size <= 0:
            raise ValueError("`fft_size` must be positive.")
        if l_min > 0:
            raise ValueError("`l_min` must be nonpositive.")
        self._fft_size = int(fft_size)
        self._l_min = int(l_min)
        self._cp_scalar: int | None = None
        self.register_buffer("_cyclic_prefix_length", None, persistent=False)
        self.register_buffer("_ind", None, persistent=False)
        self.cyclic_prefix_length = cyclic_prefix_length

        real_dtype = dtype.to_real()
        k = torch.arange(self._fft_size, dtype=real_dtype, device=device)
        phase = (-2.0 * math.pi * self._l_min / self._fft_size) * k
        self.register_buffer("_phase_compensation", torch.exp(torch.complex(torch.zeros_like(phase), phase)),
                             persistent=False)

    @property
    def fft_size(self) -> int:
        return self._fft_size

    @property
    def l_min(self) -> int:
        return self._l_min

    @property
    def cyclic_prefix_length(self) -> Tensor:
        return self._cyclic_prefix_length

    @cyclic_prefix_length.setter
    def cyclic_prefix_length(self, value: int | Sequence[int] | np.ndarray | Tensor) -> None:
        if isinstance(value, (int, np.integer)):
            t = torch.tensor(int(value), dtype=torch.int32)
        elif isinstance(value, Tensor):
            t = value.to(dtype=torch.int32)
        else:
            t = torch.as_tensor(value, dtype=torch.int32)
        if t.dim() > 1:
            raise ValueError("`cyclic_prefix_length` must be of rank 0 or 1.")
        if bool((t < 0).any()):
            raise ValueError("`cyclic_prefix_length` must be nonnegative.")
        if t.numel() == 1:
            self.register_buffer("_cyclic_prefix_length", t.reshape(()), persistent=False)
            self._cp_scalar = int(t.item())
            self.register_buffer("_ind", None, persistent=False)
        else:
            self.register_buffer("_cyclic_prefix_length", t, persistent=False)
            self._cp_scalar = None
            cp_lengths = t.tolist()
            offset = 0
            rows = []
            for cp_i in cp_lengths:
                start = offset + cp_i
                rows.append(torch.arange(start, start + self._fft_size, dtype=torch.int64))
                offset = start + self._fft_size
            self.register_buffer("_ind", torch.stack(rows, dim=0), persistent=False)

    def forward(self, inputs: Tensor) -> Tensor:
        if self._cp_scalar is not None:
            cp = self._cp_scalar
            sym_len = self._fft_size + cp
            rest = inputs.shape[-1] % sym_len
            if rest > 0:
                inputs = inputs[..., :-rest]
            x = inputs.reshape(*inputs.shape[:-1], -1, sym_len)
            if cp > 0:
                x = x[..., cp:]
        else:
            x = inputs[..., self._ind.to(inputs.device)]

        x = torch.fft.fft(x, dim=-1, norm="ortho")
        rot = self._phase_compensation.to(dtype=x.dtype, device=x.device)
        x = x * rot
        return torch.fft.fftshift(x, dim=-1)

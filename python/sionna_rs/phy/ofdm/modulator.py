"""OFDM time-domain modulator with optional (scalar or per-symbol) cyclic prefix.

Follows `OFDMModulator` in Sionna 2.2.1's `sionna/phy/ofdm/modulator.py`
(kind a, plain PyTorch). Uses unitary (`norm="ortho"`) IFFT matching Sionna's
`sionna.phy.signal.ifft`.
"""

from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor, nn

__all__ = ["OFDMModulator"]


class OFDMModulator(nn.Module):
    """Converts a frequency-domain OFDM resource grid `[..., num_ofdm_symbols, fft_size]`
    to a serialized time-domain waveform with cyclic prefix prepended to each symbol.

    :param cyclic_prefix_length: nonnegative int or 1D sequence of per-symbol CP lengths.
    """

    def __init__(self, cyclic_prefix_length: int | Sequence[int] | np.ndarray | Tensor = 0):
        super().__init__()
        self._cp_scalar: int | None = None
        self._cached_shape: tuple[int, int] | None = None
        self.register_buffer("_cyclic_prefix_length", None, persistent=False)
        self.register_buffer("_ind", None, persistent=False)
        self.cyclic_prefix_length = cyclic_prefix_length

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
        else:
            self.register_buffer("_cyclic_prefix_length", t, persistent=False)
            self._cp_scalar = None
        self._cached_shape = None

    def _ensure_indices(self, num_ofdm_symbols: int, fft_size: int, device: torch.device) -> Tensor:
        if self._cached_shape == (num_ofdm_symbols, fft_size) and self._ind is not None:
            if self._ind.device != device:
                self._ind = self._ind.to(device)
            return self._ind
        cp_lengths = self._cyclic_prefix_length.tolist()
        if len(cp_lengths) != num_ofdm_symbols:
            raise ValueError("`cyclic_prefix_length` must have length `num_ofdm_symbols`.")
        if any(c > fft_size for c in cp_lengths):
            raise ValueError("`cyclic_prefix_length` cannot be larger than `fft_size`.")
        chunks = []
        for i, cp_i in enumerate(cp_lengths):
            end = (i + 1) * fft_size
            if cp_i > 0:
                chunks.append(torch.arange(end - cp_i, end, dtype=torch.int64, device=device))
            chunks.append(torch.arange(i * fft_size, end, dtype=torch.int64, device=device))
        ind = torch.cat(chunks)
        self.register_buffer("_ind", ind, persistent=False)
        self._cached_shape = (num_ofdm_symbols, fft_size)
        return ind

    def forward(self, inputs: Tensor) -> Tensor:
        num_ofdm_symbols, fft_size = inputs.shape[-2], inputs.shape[-1]
        x_freq = torch.fft.ifftshift(inputs, dim=-1)
        x_time = torch.fft.ifft(x_freq, dim=-1, norm="ortho")

        if self._cp_scalar is not None:
            cp = self._cp_scalar
            if cp > fft_size:
                raise ValueError("`cyclic_prefix_length` cannot be larger than `fft_size`.")
            if cp > 0:
                x_time = torch.cat([x_time[..., -cp:], x_time], dim=-1)
            return x_time.reshape(*x_time.shape[:-2], -1)

        ind = self._ensure_indices(num_ofdm_symbols, fft_size, inputs.device)
        return x_time.reshape(*x_time.shape[:-2], -1)[..., ind]

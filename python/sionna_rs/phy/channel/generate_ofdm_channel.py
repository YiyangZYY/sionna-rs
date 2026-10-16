"""OFDM channel frequency response generator.

Follows `GenerateOFDMChannel` in Sionna 2.2.1's
`sionna/phy/channel/generate_ofdm_channel.py` (kind a, plain PyTorch).
"""

from collections.abc import Callable

import torch
from torch import Tensor, nn

from sionna_rs.phy.channel.utils import cir_to_ofdm_channel, subcarrier_frequencies

__all__ = ["GenerateOFDMChannel"]


class GenerateOFDMChannel(nn.Module):
    """Samples CIRs from `channel_model` at the OFDM symbol rate and converts
    them to channel frequency responses `[batch, num_rx, num_rx_ant, num_tx,
    num_tx_ant, num_ofdm_symbols, fft_size]`."""

    def __init__(self, channel_model: Callable, resource_grid,
                 normalize_channel: bool = False,
                 dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None):
        super().__init__()
        self._cir_sampler = channel_model
        self._num_ofdm_symbols = int(resource_grid.num_ofdm_symbols)
        self._subcarrier_spacing = float(resource_grid.subcarrier_spacing)
        self._num_subcarriers = int(resource_grid.fft_size)
        self._normalize_channel = bool(normalize_channel)
        self._sampling_frequency = 1.0 / float(resource_grid.ofdm_symbol_duration)
        real_dtype = dtype.to_real() if dtype.is_complex else dtype
        self.register_buffer(
            "_frequencies",
            subcarrier_frequencies(self._num_subcarriers, self._subcarrier_spacing,
                                   dtype=real_dtype, device=device),
            persistent=False,
        )

    def forward(self, batch_size: int | None = None) -> Tensor:
        h, tau = self._cir_sampler(batch_size, self._num_ofdm_symbols, self._sampling_frequency)
        return cir_to_ofdm_channel(self._frequencies, h, tau, self._normalize_channel)

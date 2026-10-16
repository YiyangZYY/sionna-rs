"""Ideal single-tap OFDM channel: generates `h_freq` and applies it with optional AWGN.

Follows `OFDMChannel` in Sionna 2.2.1's `sionna/phy/channel/ofdm_channel.py`
(kind a, plain PyTorch).
"""

from collections.abc import Callable

import torch
from torch import Tensor, nn

from sionna_rs.phy.channel.apply_ofdm_channel import ApplyOFDMChannel
from sionna_rs.phy.channel.generate_ofdm_channel import GenerateOFDMChannel

__all__ = ["OFDMChannel"]


class OFDMChannel(nn.Module):
    """Generates OFDM channel frequency responses from `channel_model` and applies
    them to `[batch, num_tx, num_tx_ant, num_ofdm_symbols, fft_size]` inputs."""

    def __init__(self, channel_model: Callable, resource_grid,
                 normalize_channel: bool = False,
                 return_channel: bool = False,
                 dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None,
                 generator: torch.Generator | None = None):
        super().__init__()
        self._return_channel = bool(return_channel)
        self._generate_channel = GenerateOFDMChannel(
            channel_model, resource_grid, normalize_channel=normalize_channel,
            dtype=dtype, device=device,
        )
        self._apply_channel = ApplyOFDMChannel(generator)

    @property
    def generate(self) -> GenerateOFDMChannel:
        return self._generate_channel

    @property
    def apply_channel(self) -> ApplyOFDMChannel:
        return self._apply_channel

    def forward(self, x: Tensor, no: float | Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
        h_freq = self._generate_channel(x.shape[0])
        y = self._apply_channel(x, h_freq, no)
        return (y, h_freq) if self._return_channel else y

"""Applies a single-tap OFDM channel frequency response plus optional AWGN.

Follows `ApplyOFDMChannel` in Sionna 2.2.1's
`sionna/phy/channel/apply_ofdm_channel.py` (kind a, plain PyTorch).
"""

import torch
from torch import Tensor, nn

from sionna_rs.phy.channel.awgn import AWGN

__all__ = ["ApplyOFDMChannel"]


class ApplyOFDMChannel(nn.Module):
    """Applies `[batch, num_rx, num_rx_ant, num_tx, num_tx_ant, num_ofdm, fft_size]`
    frequency responses to `[batch, num_tx, num_tx_ant, num_ofdm, fft_size]` inputs
    and optionally adds AWGN of variance `no`."""

    def __init__(self, generator: torch.Generator | None = None):
        super().__init__()
        self._awgn = AWGN(generator)

    def forward(self, x: Tensor, h_freq: Tensor, no: float | Tensor | None = None) -> Tensor:
        # Insert num_rx and num_rx_ant axes: [B, 1, 1, Tx, TxA, S, F].
        y = (h_freq * x.unsqueeze(1).unsqueeze(1)).sum(dim=(3, 4))
        return y if no is None else self._awgn(y, no)

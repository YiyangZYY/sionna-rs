"""Applies time-variant discrete-time channel taps plus optional AWGN.

Follows `ApplyTimeChannel` in Sionna 2.2.1's
`sionna/phy/channel/apply_time_channel.py` (kind a, plain PyTorch).
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sionna_rs.phy.channel.awgn import AWGN
from sionna_rs.phy.channel.utils import _toeplitz

__all__ = ["ApplyTimeChannel"]


class ApplyTimeChannel(nn.Module):
    """Filters `[batch, num_tx, num_tx_ant, num_time_samples]` by time-variant
    taps `[batch, num_rx, num_rx_ant, num_tx, num_tx_ant, num_time_samples + l_tot - 1, l_tot]`
    and optionally adds AWGN of variance `no`."""

    def __init__(self, num_time_samples: int, l_tot: int,
                 device: torch.device | str | None = None,
                 generator: torch.Generator | None = None):
        super().__init__()
        self._awgn = AWGN(generator)
        self._num_time_samples = int(num_time_samples)
        self._l_tot = int(l_tot)

        first_col = torch.cat([
            torch.arange(0, self._num_time_samples, dtype=torch.int64, device=device),
            torch.full((self._l_tot - 1,), self._num_time_samples, dtype=torch.int64, device=device),
        ])
        first_row = torch.cat([
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.full((self._l_tot - 1,), self._num_time_samples, dtype=torch.int64, device=device),
        ])
        self.register_buffer("_g", _toeplitz(first_col, first_row), persistent=False)

    @property
    def num_time_samples(self) -> int:
        return self._num_time_samples

    @property
    def l_tot(self) -> int:
        return self._l_tot

    def forward(self, x: Tensor, h_time: Tensor, no: float | Tensor | None = None) -> Tensor:
        x_pad = F.pad(x, (0, 1))
        x_exp = x_pad.unsqueeze(1).unsqueeze(1)[..., self._g.to(x.device)]
        y = (h_time * x_exp).sum(dim=-1).sum(dim=(3, 4))
        return y if no is None else self._awgn(y, no)

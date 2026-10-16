"""Time-domain discrete channel tap generator.

Follows `GenerateTimeChannel` in Sionna 2.2.1's
`sionna/phy/channel/generate_time_channel.py` (kind a, plain PyTorch).
"""

from collections.abc import Callable

from torch import Tensor, nn

from sionna_rs.phy.channel.utils import cir_to_time_channel

__all__ = ["GenerateTimeChannel"]


class GenerateTimeChannel(nn.Module):
    """Samples CIRs at `bandwidth` and returns sinc-filtered taps `[batch, num_rx,
    num_rx_ant, num_tx, num_tx_ant, num_time_samples + l_max - l_min, l_tot]`."""

    def __init__(self, channel_model: Callable, bandwidth: float,
                 num_time_samples: int, l_min: int, l_max: int,
                 normalize_channel: bool = False):
        super().__init__()
        self._cir_sampler = channel_model
        self._bandwidth = float(bandwidth)
        self._num_time_samples = int(num_time_samples)
        self._l_min = int(l_min)
        self._l_max = int(l_max)
        self._l_tot = self._l_max - self._l_min + 1
        self._normalize_channel = bool(normalize_channel)

    @property
    def l_min(self) -> int:
        return self._l_min

    @property
    def l_max(self) -> int:
        return self._l_max

    @property
    def l_tot(self) -> int:
        return self._l_tot

    @property
    def bandwidth(self) -> float:
        return self._bandwidth

    @property
    def num_time_samples(self) -> int:
        return self._num_time_samples

    def forward(self, batch_size: int | None = None) -> Tensor:
        h, tau = self._cir_sampler(
            batch_size, self._num_time_samples + self._l_tot - 1, self._bandwidth
        )
        return cir_to_time_channel(
            self._bandwidth, h, tau, self._l_min, self._l_max, self._normalize_channel
        )

"""Time-domain channel: generates time-variant taps and filters inputs with optional AWGN.

Follows `TimeChannel` in Sionna 2.2.1's `sionna/phy/channel/time_channel.py`
(kind a, plain PyTorch).
"""

from collections.abc import Callable

import torch
from torch import Tensor, nn

from sionna_rs.phy.channel.apply_time_channel import ApplyTimeChannel
from sionna_rs.phy.channel.generate_time_channel import GenerateTimeChannel
from sionna_rs.phy.channel.utils import time_lag_discrete_time_channel

__all__ = ["TimeChannel"]


class TimeChannel(nn.Module):
    """Generates discrete-time channel taps from `channel_model` and filters
    `[batch, num_tx, num_tx_ant, num_time_samples]` inputs."""

    def __init__(self, channel_model: Callable, bandwidth: float,
                 num_time_samples: int,
                 maximum_delay_spread: float = 3e-6,
                 l_min: int | None = None,
                 l_max: int | None = None,
                 normalize_channel: bool = False,
                 return_channel: bool = False,
                 device: torch.device | str | None = None,
                 generator: torch.Generator | None = None):
        super().__init__()
        l_min_def, l_max_def = time_lag_discrete_time_channel(bandwidth, maximum_delay_spread)
        self._l_min = l_min_def if l_min is None else int(l_min)
        self._l_max = l_max_def if l_max is None else int(l_max)
        self._l_tot = self._l_max - self._l_min + 1
        self._bandwidth = float(bandwidth)
        self._num_time_samples = int(num_time_samples)
        self._return_channel = bool(return_channel)

        self._generate_channel = GenerateTimeChannel(
            channel_model, self._bandwidth, self._num_time_samples,
            self._l_min, self._l_max, normalize_channel=normalize_channel,
        )
        self._apply_channel = ApplyTimeChannel(
            self._num_time_samples, self._l_tot, device=device, generator=generator,
        )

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

    @property
    def generate(self) -> GenerateTimeChannel:
        return self._generate_channel

    @property
    def apply_channel(self) -> ApplyTimeChannel:
        return self._apply_channel

    def forward(self, x: Tensor, no: float | Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
        h_time = self._generate_channel(x.shape[0])
        y = self._apply_channel(x, h_time, no)
        return (y, h_time) if self._return_channel else y

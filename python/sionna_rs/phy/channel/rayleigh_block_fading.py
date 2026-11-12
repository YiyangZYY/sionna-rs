"""Rayleigh block fading as a channel impulse response.

Follows `RayleighBlockFading` in Sionna 2.2.1's
`sionna/phy/channel/rayleigh_block_fading.py` (kind a, plain PyTorch).

One path with zero delay and an i.i.d. `CN(0, 1)` coefficient per antenna
pair, held for all time steps of a batch example (block fading). The output
has the layout every channel model gives the OFDM and time-domain channels.
"""

import torch
from torch import Tensor

from sionna_rs.phy.channel.channel_model import ChannelModel


class RayleighBlockFading(ChannelModel):
    """Path coefficients and delays of a Rayleigh block-fading channel.

    :param num_rx, num_rx_ant, num_tx, num_tx_ant: receivers, antennas per
        receiver, transmitters, antennas per transmitter.
    :param dtype: `torch.complex64` or `torch.complex128`; delays use the
        matching real dtype.
    :param generator: the random generator, on `device`; PyTorch's global
        one if None.

    Input: `batch_size`, `num_time_steps` (and `sampling_frequency`, unused,
    as in Sionna's channel-model interface). Output:
    - `a`: `[batch, num_rx, num_rx_ant, num_tx, num_tx_ant, 1, num_time_steps]`
      complex path coefficients, the same at every time step (an expanded view);
    - `tau`: `[batch, num_rx, num_tx, 1]` path delays in seconds, all zero.
    """

    def __init__(self, num_rx: int, num_rx_ant: int, num_tx: int, num_tx_ant: int,
                 dtype: torch.dtype = torch.complex64, device: torch.device | str | None = None,
                 generator: torch.Generator | None = None):
        super().__init__()
        self.num_rx, self.num_rx_ant = num_rx, num_rx_ant
        self.num_tx, self.num_tx_ant = num_tx, num_tx_ant
        self.dtype, self.device, self.generator = dtype, device, generator

    def forward(self, batch_size: int, num_time_steps: int,
                sampling_frequency: float | None = None) -> tuple[Tensor, Tensor]:
        shape = (batch_size, self.num_rx, self.num_rx_ant, self.num_tx, self.num_tx_ant, 1, 1)
        a = torch.randn(shape, dtype=self.dtype, device=self.device, generator=self.generator)
        tau = torch.zeros(batch_size, self.num_rx, self.num_tx, 1, dtype=self.dtype.to_real(),
                          device=self.device)
        return a.expand(*shape[:-1], num_time_steps), tau

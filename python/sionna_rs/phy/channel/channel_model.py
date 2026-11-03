"""The interface every channel model offers.

Follows `ChannelModel` in Sionna 2.2.1's `sionna/phy/channel/channel_model.py`.
A channel model draws channel impulse responses: `CDL`, `TDL`, the TR 38.901
system-level models (`UMa`, `UMi`, `RMa`, `InH`, `InF`) and `CIRDataset`.
`GenerateOFDMChannel` and `GenerateTimeChannel` accept any of them.
"""

from abc import ABC, abstractmethod

from torch import Tensor, nn

__all__ = ["ChannelModel"]


class ChannelModel(nn.Module, ABC):
    """Draws `(a, tau)`.

    - `a`: `[batch, num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, num_time_steps]`,
      complex path coefficients;
    - `tau`: `[batch, num_rx, num_tx, num_paths]`, path delays [s].
    """

    @abstractmethod
    def forward(self, batch_size: int | None, num_time_steps: int,
                sampling_frequency: float) -> tuple[Tensor, Tensor]:
        """`batch_size` may be ignored by models whose batch is fixed elsewhere."""

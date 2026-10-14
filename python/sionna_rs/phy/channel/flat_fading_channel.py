"""Flat-fading MIMO channels: `y = H x + n`.

Follows `GenerateFlatFadingChannel`, `ApplyFlatFadingChannel` and
`FlatFadingChannel` in Sionna 2.2.1's `sionna/phy/channel/flat_fading_channel.py`
(kind a, plain PyTorch).

`H` (`[batch, M, K]`) has i.i.d. `CN(0, 1)` entries, optionally coloured by a
spatial correlation model (`spatial_correlation.py`); `n` is AWGN of variance
`no` per complex dimension. The draws come from PyTorch's generator, so they
do not match Sionna's draw for draw, only in distribution.
"""

import torch
from torch import Tensor, nn

from sionna_rs.phy.channel.awgn import AWGN


class GenerateFlatFadingChannel(nn.Module):
    """Random flat-fading channel matrices.

    :param num_tx_ant: transmit antennas, `K`.
    :param num_rx_ant: receive antennas, `M`.
    :param spatial_corr: a `KroneckerModel` or `PerColumnModel`, or None.
    :param dtype: `torch.complex64` or `torch.complex128`.
    :param generator: the random generator, on `device`; PyTorch's global
        one if None.

    Input: `batch_size`. Output: `h`, `[batch_size, M, K]` complex.
    """

    def __init__(self, num_tx_ant: int, num_rx_ant: int, spatial_corr: nn.Module | None = None,
                 dtype: torch.dtype = torch.complex64, device: torch.device | str | None = None,
                 generator: torch.Generator | None = None):
        super().__init__()
        self.num_tx_ant, self.num_rx_ant = num_tx_ant, num_rx_ant
        self.spatial_corr = spatial_corr
        self.dtype, self.device, self.generator = dtype, device, generator

    def forward(self, batch_size: int) -> Tensor:
        # A complex randn draws each component with variance 1/2: CN(0, 1).
        h = torch.randn(batch_size, self.num_rx_ant, self.num_tx_ant, dtype=self.dtype,
                        device=self.device, generator=self.generator)
        return h if self.spatial_corr is None else self.spatial_corr(h)


class ApplyFlatFadingChannel(nn.Module):
    """`y = H x`, plus AWGN of variance `no` when `no` is given.

    Input: `x`, `[batch, K]` complex; `h`, `[batch, M, K]`; `no`, a float or a
    tensor broadcastable to `[batch, M]`, or None. Output: `y`, `[batch, M]`.
    """

    def __init__(self, generator: torch.Generator | None = None):
        super().__init__()
        self.awgn = AWGN(generator)

    def forward(self, x: Tensor, h: Tensor, no: float | Tensor | None = None) -> Tensor:
        y = (h @ x.unsqueeze(-1)).squeeze(-1)
        return y if no is None else self.awgn(y, no)


class FlatFadingChannel(nn.Module):
    """A random flat-fading channel with AWGN: draws `H`, then applies it.

    :param num_tx_ant, num_rx_ant, spatial_corr, dtype, device, generator: as
        for `GenerateFlatFadingChannel`; the generator also draws the noise.
    :param return_channel: also return `h`, e.g. for receivers with perfect
        channel knowledge.

    Input: `x`, `[batch, K]` complex; `no` as for `ApplyFlatFadingChannel`.
    Output: `y`, `[batch, M]`, and `h`, `[batch, M, K]`, if `return_channel`.
    """

    def __init__(self, num_tx_ant: int, num_rx_ant: int, spatial_corr: nn.Module | None = None,
                 return_channel: bool = False, dtype: torch.dtype = torch.complex64,
                 device: torch.device | str | None = None,
                 generator: torch.Generator | None = None):
        super().__init__()
        self.generate = GenerateFlatFadingChannel(num_tx_ant, num_rx_ant, spatial_corr, dtype,
                                                  device, generator)
        self.apply_channel = ApplyFlatFadingChannel(generator)
        self.return_channel = return_channel

    def forward(self, x: Tensor, no: float | Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
        h = self.generate(x.shape[0])
        y = self.apply_channel(x, h, no)
        return (y, h) if self.return_channel else y

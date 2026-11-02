"""Downsampling by keeping every `samples_per_symbol`-th sample.

Follows `Downsampling` in Sionna 2.2.1's `sionna/phy/signal/downsampling.py`
(kind a, plain PyTorch).
"""

from torch import Tensor, nn

__all__ = ["Downsampling"]


class Downsampling(nn.Module):
    """Keeps samples `offset, offset + sps, offset + 2 sps, ...` along `axis`.

    :param samples_per_symbol: the downsampling factor `sps`.
    :param offset: index of the first sample kept.
    :param num_symbols: keep at most this many samples; `None` keeps all.
    """

    def __init__(self, samples_per_symbol: int, offset: int = 0,
                 num_symbols: int | None = None, axis: int = -1):
        super().__init__()
        if samples_per_symbol < 1:
            raise ValueError(f"samples_per_symbol must be a positive integer, "
                             f"got {samples_per_symbol}")
        if offset < 0:
            raise ValueError(f"offset must be a non-negative integer, got {offset}")
        if num_symbols is not None and num_symbols < 0:
            raise ValueError(f"num_symbols must be a non-negative integer or None, "
                             f"got {num_symbols}")
        self.samples_per_symbol = samples_per_symbol
        self.offset = offset
        self.num_symbols = num_symbols
        self.axis = axis

    def forward(self, x: Tensor) -> Tensor:
        x = x.movedim(self.axis, -1)[..., self.offset::self.samples_per_symbol]
        if self.num_symbols is not None:
            x = x[..., :self.num_symbols]
        return x.movedim(-1, self.axis)

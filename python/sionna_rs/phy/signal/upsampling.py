"""Upsampling by zero insertion.

Follows `Upsampling` in Sionna 2.2.1's `sionna/phy/signal/upsampling.py`
(kind a, plain PyTorch).
"""

import torch
from torch import Tensor, nn

__all__ = ["Upsampling"]


class Upsampling(nn.Module):
    """Inserts `samples_per_symbol - 1` zeros after every sample along `axis`.

    An input of length `N` becomes one of length `N * samples_per_symbol`.
    """

    def __init__(self, samples_per_symbol: int, axis: int = -1):
        super().__init__()
        if samples_per_symbol < 1:
            raise ValueError(f"samples_per_symbol must be a positive integer, "
                             f"got {samples_per_symbol}")
        self.samples_per_symbol = samples_per_symbol
        self.axis = axis

    def forward(self, x: Tensor) -> Tensor:
        x = x.movedim(self.axis, -1).unsqueeze(-1)
        x = torch.nn.functional.pad(x, (0, self.samples_per_symbol - 1))
        return x.flatten(-2).movedim(-1, self.axis)

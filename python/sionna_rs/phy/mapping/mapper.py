"""Maps bits to constellation points.

Follows `Mapper` in Sionna 2.2.1's `sionna/phy/mapping.py`. Plain PyTorch: a
gather from the constellation, which PyTorch already runs well.
"""

import torch
from torch import Tensor, nn

from sionna_rs.phy.mapping.constellation import Constellation, check_or_create


class Mapper(nn.Module):
    """Maps bits to points of a constellation.

    :param constellation_type: "qam" or "pam", with `num_bits_per_symbol`; or
        give `constellation` instead.
    :param return_indices: also return each symbol's point index.

    Input `bits`: `[..., n]`, zeros and ones of any real or integer dtype, with
    `n` a multiple of `num_bits_per_symbol`. Values are not checked, so that
    no GPU synchronisation is needed.

    Output `x`: `[..., n / num_bits_per_symbol]` complex, and with
    `return_indices` also `ind`, the same shape, `torch.int32`.
    """

    def __init__(self, constellation_type: str | None = None,
                 num_bits_per_symbol: int | None = None,
                 constellation: Constellation | None = None, return_indices: bool = False,
                 dtype: torch.dtype = torch.complex64,
                 device: torch.device | str | None = None):
        super().__init__()
        self.constellation = check_or_create(constellation_type, num_bits_per_symbol,
                                             constellation, dtype, device)
        self.return_indices = return_indices

    def forward(self, bits: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        k = self.constellation.num_bits_per_symbol
        if bits.dim() == 0 or bits.shape[-1] % k:
            raise ValueError(f"the last dimension of bits must be a multiple of {k}, "
                             f"got shape {list(bits.shape)}")
        # The label of each group of k bits, most significant first, is the
        # index of its point.
        groups = bits.to(torch.int32).unflatten(-1, (-1, k))
        weights = 2 ** torch.arange(k - 1, -1, -1, dtype=torch.int32, device=bits.device)
        ind = (groups * weights).sum(-1, dtype=torch.int32)
        x = self.constellation()[ind]
        return (x, ind) if self.return_indices else x

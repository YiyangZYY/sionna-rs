"""Random bits and random constellation symbols.

Follows `BinarySource`, `SymbolSource`, `QAMSource` and `PAMSource` in Sionna
2.2.1's `sionna/phy/mapping.py`. Plain PyTorch. Each takes an optional
`torch.Generator`; without one, PyTorch's global generator for the device is
used (and `torch.manual_seed` makes runs repeatable).
"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from sionna_rs.phy.mapping.constellation import Constellation, check_or_create
from sionna_rs.phy.mapping.mapper import Mapper


class BinarySource(nn.Module):
    """Random bits, each 0 or 1 with probability 1/2.

    :param dtype: the dtype of the bits.
    :param generator: the random generator, on `device`; PyTorch's global
        one if None.

    Input: the shape. Output: bits of that shape.
    """

    def __init__(self, dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None,
                 generator: torch.Generator | None = None):
        super().__init__()
        self.dtype, self.device, self.generator = dtype, device, generator

    def forward(self, shape: Sequence[int]) -> Tensor:
        return torch.randint(0, 2, tuple(shape), dtype=self.dtype, device=self.device,
                             generator=self.generator)


class SymbolSource(nn.Module):
    """Random constellation symbols, drawn by mapping random bits.

    :param constellation_type: "qam" or "pam", with `num_bits_per_symbol`; or
        give `constellation` instead.
    :param return_indices: also return each symbol's point index.
    :param return_bits: also return the bits each symbol carries.
    :param dtype: the complex dtype of the symbols; the bits use its real dtype.
    :param generator: as for `BinarySource`.

    Input: the shape, at least one dimension. Output: symbols of that shape,
    then, if asked for, their indices (the same shape, `torch.int32`) and
    their bits (`[*shape[:-1], shape[-1] * num_bits_per_symbol]`), as a tuple.
    """

    def __init__(self, constellation_type: str | None = None,
                 num_bits_per_symbol: int | None = None,
                 constellation: Constellation | None = None, return_indices: bool = False,
                 return_bits: bool = False, dtype: torch.dtype = torch.complex64,
                 device: torch.device | str | None = None,
                 generator: torch.Generator | None = None):
        super().__init__()
        constellation = check_or_create(constellation_type, num_bits_per_symbol,
                                        constellation, dtype, device)
        self.num_bits_per_symbol = constellation.num_bits_per_symbol
        self.return_indices, self.return_bits = return_indices, return_bits
        self.binary_source = BinarySource(dtype.to_real(), device, generator)
        self.mapper = Mapper(constellation=constellation, return_indices=True)

    def forward(self, shape: Sequence[int]) -> Tensor | tuple[Tensor, ...]:
        shape = list(shape)
        if not shape:
            raise ValueError("shape must have at least one dimension")
        bits = self.binary_source(shape[:-1] + [shape[-1] * self.num_bits_per_symbol])
        x, ind = self.mapper(bits)
        out = (x,) + ((ind,) if self.return_indices else ()) + ((bits,) if self.return_bits else ())
        return out if len(out) > 1 else x


class QAMSource(SymbolSource):
    """Random square QAM symbols: `SymbolSource` with a QAM constellation."""

    def __init__(self, num_bits_per_symbol: int, return_indices: bool = False,
                 return_bits: bool = False, dtype: torch.dtype = torch.complex64,
                 device: torch.device | str | None = None,
                 generator: torch.Generator | None = None):
        super().__init__("qam", num_bits_per_symbol, return_indices=return_indices,
                         return_bits=return_bits, dtype=dtype, device=device,
                         generator=generator)


class PAMSource(SymbolSource):
    """Random PAM symbols: `SymbolSource` with a PAM constellation."""

    def __init__(self, num_bits_per_symbol: int, return_indices: bool = False,
                 return_bits: bool = False, dtype: torch.dtype = torch.complex64,
                 device: torch.device | str | None = None,
                 generator: torch.Generator | None = None):
        super().__init__("pam", num_bits_per_symbol, return_indices=return_indices,
                         return_bits=return_bits, dtype=dtype, device=device,
                         generator=generator)

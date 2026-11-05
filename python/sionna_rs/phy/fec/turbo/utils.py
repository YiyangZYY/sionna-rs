"""Turbo-code helpers: default polynomials, puncturing and trellis termination.

Follows `sionna/phy/fec/turbo/utils.py` in Sionna 2.2.1 (kind py), as used by
3GPP TS 36.212 Sec. 5.1.3.2: two rate-1/2 recursive systematic encoders, the
second fed through the internal interleaver, give the streams
`(systematic, parity 1, parity 2)` at each time; puncturing keeps a pattern of
them, and termination appends the tail bits of both encoders.
"""

import math

import torch
from torch import Tensor

__all__ = ["polynomial_selector", "puncture_pattern", "puncture_mask", "TurboTermination"]

_POLYNOMIALS = {3: ("111", "101"), 4: ("1011", "1101"), 5: ("10011", "11011"),
                6: ("111101", "101011")}


def polynomial_selector(constraint_length: int) -> tuple[str, str]:
    """The constituent code for a constraint length of 3 to 6; 4 is the LTE code."""
    if not isinstance(constraint_length, int):
        raise TypeError("constraint_length must be int.")
    if not 2 < constraint_length < 7:
        raise ValueError("Unsupported constraint_length.")
    return _POLYNOMIALS[constraint_length]


def puncture_pattern(turbo_coderate: float, conv_coderate: float, device=None) -> Tensor:
    """Which of `(systematic, parity 1, parity 2)` to keep, one row per time
    of a period: `[period, 3]` bool."""
    if conv_coderate != 0.5:
        raise ValueError("Only conv_coderate=0.5 is supported.")
    if turbo_coderate == 1 / 2:
        pattern = [[1, 1, 0], [1, 0, 1]]  # alternate the two parities
    elif turbo_coderate == 1 / 3:
        pattern = [[1, 1, 1]]
    else:
        raise NotImplementedError("turbo_coderate not supported.")
    return torch.tensor(pattern, dtype=torch.bool, device=device)


def puncture_mask(pattern: Tensor, num_times: int) -> Tensor:
    """The `[num_times * 3]` mask of the bits kept at times `0..num_times`:
    time `t` takes row `t mod period` of `pattern`."""
    rows = torch.arange(num_times, device=pattern.device) % pattern.shape[0]
    return pattern[rows].reshape(-1)


class TurboTermination:
    """How the tail bits of the two constituent encoders are packed into
    turbo symbols of `num_bitstreams` bits.

    Each encoder ends with `mu` symbols of `conv_n` bits; the `2 conv_n mu`
    tail bits, first encoder first, fill `ceil(2 conv_n mu / num_bitstreams)`
    turbo symbols, zero-padded.
    """

    def __init__(self, constraint_length: int, conv_n: int = 2, num_conv_encs: int = 2,
                 num_bitstreams: int = 3):
        if num_conv_encs != 2:
            raise NotImplementedError("Only num_conv_encs=2 supported.")
        self.mu = int(constraint_length) - 1
        self.conv_n = int(conv_n)
        self.num_conv_encs = int(num_conv_encs)
        self.num_bitstreams = int(num_bitstreams)

    def get_num_term_syms(self) -> int:
        """Turbo symbols taken by the tail bits."""
        return math.ceil(self.conv_n * self.num_conv_encs * self.mu / self.num_bitstreams)

    def termbits_conv2turbo(self, term_bits1: Tensor, term_bits2: Tensor) -> Tensor:
        """`[..., conv_n mu]` tails of both encoders to `[..., 3 num_term_syms]`."""
        term_bits = torch.cat([term_bits1, term_bits2], dim=-1)
        extra = self.num_bitstreams * self.get_num_term_syms() - term_bits.shape[-1]
        if extra > 0:
            term_bits = torch.cat([term_bits, term_bits.new_zeros(*term_bits.shape[:-1], extra)],
                                  dim=-1)
        return term_bits

    def term_bits_turbo2conv(self, term_bits: Tensor) -> tuple[Tensor, Tensor]:
        """The inverse: the tails of the first and the second encoder."""
        if term_bits.shape[-1] % self.num_bitstreams != 0:
            raise ValueError("The tail must fill whole turbo symbols.")
        n = self.conv_n * self.mu
        return term_bits[..., :n], term_bits[..., n:2 * n]

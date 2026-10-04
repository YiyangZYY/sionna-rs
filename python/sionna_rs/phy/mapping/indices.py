"""Symbol indices to bits, and square QAM indices to and from two PAM indices.

Follows `SymbolInds2Bits`, `QAM2PAM` and `PAM2QAM` in Sionna 2.2.1's
`sionna/phy/mapping.py`. Plain PyTorch: each is a lookup in a small table.

A square QAM point's even label bits give its real part and its odd label bits
its imaginary part (see `qam`), so each half is a PAM index of its own.
"""

import torch
from torch import Tensor, nn

from sionna_rs.phy.mapping.constellation import _labels


def _check_square_qam(num_bits_per_symbol: int) -> int:
    k = num_bits_per_symbol
    if not (isinstance(k, int) and k > 0 and k % 2 == 0):
        raise ValueError(f"num_bits_per_symbol must be a positive even integer, got {k}")
    return k


def _value(bits: Tensor) -> Tensor:
    """The integer whose binary digits, most significant first, are `bits`
    along the last axis."""
    weights = 2 ** torch.arange(bits.shape[-1] - 1, -1, -1)
    return (bits * weights).sum(-1)


class SymbolInds2Bits(nn.Module):
    """The bit labels of symbol indices.

    :param num_bits_per_symbol: bits per symbol.
    :param dtype: the real dtype of the bits.

    Input: symbol indices of any shape, integer. Output: their labels, the
    input's shape plus `[num_bits_per_symbol]`, most significant bit first.
    """

    def __init__(self, num_bits_per_symbol: int, dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None):
        super().__init__()
        self.register_buffer("labels", _labels(num_bits_per_symbol).to(dtype=dtype, device=device))

    def forward(self, symbol_ind: Tensor) -> Tensor:
        return self.labels[symbol_ind]


class QAM2PAM(nn.Module):
    """Square QAM indices to the PAM indices of their real and imaginary parts.

    :param num_bits_per_symbol: bits per QAM symbol (even).

    Input: QAM indices of any shape. Output: `(ind_pam1, ind_pam2)`, the same
    shape, `torch.int32`: the PAM index of the real part (even label bits) and
    of the imaginary part (odd label bits).
    """

    def __init__(self, num_bits_per_symbol: int, device: torch.device | str | None = None):
        super().__init__()
        bits = _labels(_check_square_qam(num_bits_per_symbol))
        self.register_buffer("pam1", _value(bits[:, 0::2]).to(torch.int32).to(device))
        self.register_buffer("pam2", _value(bits[:, 1::2]).to(torch.int32).to(device))

    def forward(self, ind_qam: Tensor) -> tuple[Tensor, Tensor]:
        return self.pam1[ind_qam], self.pam2[ind_qam]


class PAM2QAM(nn.Module):
    """Two PAM indices (or logits) to the square QAM index (or logits) they make.

    :param num_bits_per_symbol: bits per QAM symbol (even).
    :param hard_in_out: indices in and out (default); otherwise logits.

    With indices: `pam1` and `pam2` of the same shape, the PAM indices of the
    real and imaginary parts; output the QAM index, that shape, `torch.int32`.

    With logits: `pam1` and `pam2`, `[..., 2**(num_bits_per_symbol/2)]`; output
    `[..., 2**num_bits_per_symbol]`, the logit of each QAM point as the sum of
    its two PAM logits.
    """

    def __init__(self, num_bits_per_symbol: int, hard_in_out: bool = True,
                 device: torch.device | str | None = None):
        super().__init__()
        k = _check_square_qam(num_bits_per_symbol)
        # Interleave the label bits of every pair of PAM indices: the first
        # PAM index gives the even QAM bits, the second the odd ones.
        pam_bits = _labels(k // 2)
        m = len(pam_bits)
        bits = torch.empty(m, m, k, dtype=torch.int64)
        bits[:, :, 0::2] = pam_bits[:, None, :]
        bits[:, :, 1::2] = pam_bits[None, :, :]
        self.register_buffer("qam", _value(bits).to(torch.int32).to(device))  # [m, m]
        self.hard_in_out = hard_in_out

    def forward(self, pam1: Tensor, pam2: Tensor) -> Tensor:
        if self.hard_in_out:
            return self.qam[pam1.long(), pam2.long()]
        # Logits of every (pam1, pam2) pair, flattened in that pair order,
        # then put in QAM index order.
        pairs = (pam1.unsqueeze(-1) + pam2.unsqueeze(-2)).flatten(-2)
        order = torch.argsort(self.qam.flatten())
        return pairs[..., order]

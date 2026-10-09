"""Cyclic Redundancy Check (CRC) encoding and verification.

Follows 3GPP TS 38.212 section 5.1 and `CRCEncoder` / `CRCDecoder` in Sionna
2.2.1's `sionna/phy/fec/crc.py`. Plain PyTorch (kind a): builds the systematic
`[k, crc_length]` generator matrix in O(k) by shifting a remainder across
polynomial division, then computes parity bits with a single matmul mod 2.
"""

import torch
from torch import Tensor, nn

# Generator polynomials (exponents of non-zero terms), 3GPP TS 38.212 Table 5.1.
POLYNOMIALS: dict[str, tuple[int, tuple[int, ...]]] = {
    "CRC24A": (24, (24, 23, 18, 17, 14, 11, 10, 7, 6, 5, 4, 3, 1, 0)),
    "CRC24B": (24, (24, 23, 6, 5, 1, 0)),
    "CRC24C": (24, (24, 23, 21, 20, 17, 15, 13, 12, 8, 4, 2, 1, 0)),
    "CRC16": (16, (16, 12, 5, 0)),
    "CRC11": (11, (11, 10, 9, 5, 0)),
    "CRC6": (6, (6, 5, 0)),
}


def _crc_generator_matrix(k: int, crc_degree: str) -> Tensor:
    """The `[k, crc_length]` binary generator matrix of the CRC parity bits.

    Row `k - 1 - i` is the remainder of `x^(i + crc_length)` divided by the
    generator polynomial (MSB first), computed in O(k) by stepping one shift at
    a time.
    """
    length, coeffs = POLYNOMIALS[crc_degree]
    poly = 0
    for c in coeffs:
        poly |= 1 << c
    top = 1 << length
    rem = 1 << (length - 1)
    rows = []
    for _ in range(k):
        rem <<= 1
        if rem & top:
            rem ^= poly
        rows.append([(rem >> (length - 1 - b)) & 1 for b in range(length)])
    rows.reverse()
    return torch.tensor(rows, dtype=torch.float32)


class CRCEncoder(nn.Module):
    """Appends a 5G NR CRC to the last dimension of a binary tensor.

    :param crc_degree: one of `CRC24A`, `CRC24B`, `CRC24C`, `CRC16`, `CRC11`, `CRC6`.
    :param k: optional input length; pre-builds the generator matrix when given
        (required for `torch.compile` and CUDA-graph capture).

    Input: `bits`, `[..., k]`, zeros and ones.
    Output: `[..., k + crc_length]`, same dtype and device as `bits`.
    """

    def __init__(self, crc_degree: str, k: int | None = None,
                 device: torch.device | str | None = None):
        super().__init__()
        if crc_degree not in POLYNOMIALS:
            raise ValueError(f"unknown CRC polynomial {crc_degree!r}")
        self.crc_degree = crc_degree
        self.crc_length = POLYNOMIALS[crc_degree][0]
        self._device = device
        self.k: int | None = None
        self.n: int | None = None
        self.register_buffer("_g_mat", None)
        if k is not None:
            self._build(int(k), device)

    def _build(self, k: int, device: torch.device | str | None) -> None:
        if k < 0:
            raise ValueError(f"k cannot be negative, got {k}")
        g_mat = _crc_generator_matrix(k, self.crc_degree).to(device)
        self.register_buffer("_g_mat", g_mat)
        self.k = k
        self.n = k + self.crc_length

    def forward(self, bits: Tensor) -> Tensor:
        k = bits.shape[-1]
        if self._g_mat is None or k != self.k:
            self._build(k, bits.device)
        g = self._g_mat.to(dtype=bits.dtype, device=bits.device)
        parity = (bits @ g).to(torch.int32).bitwise_and(1).to(bits.dtype)
        return torch.cat([bits, parity], dim=-1)


class CRCDecoder(nn.Module):
    """Verifies and strips the trailing CRC parity bits.

    :param crc_encoder: the matching `CRCEncoder`.

    Input: `x_crc`, `[..., k + crc_length]`.
    Output: `(bits, crc_valid)` with shapes `[..., k]` and `[..., 1]` (bool).
    """

    def __init__(self, crc_encoder: CRCEncoder):
        super().__init__()
        if not isinstance(crc_encoder, CRCEncoder):
            raise TypeError("crc_encoder must be a CRCEncoder")
        self.encoder = crc_encoder
        self.crc_degree = crc_encoder.crc_degree
        self.crc_length = crc_encoder.crc_length

    def forward(self, x_crc: Tensor) -> tuple[Tensor, Tensor]:
        if x_crc.shape[-1] < self.crc_length:
            raise ValueError(
                f"input length {x_crc.shape[-1]} is shorter than CRC length {self.crc_length}"
            )
        info = x_crc[..., :-self.crc_length]
        rx_parity = x_crc[..., -self.crc_length:]
        expected = self.encoder(info)[..., -self.crc_length:]
        valid = (rx_parity == expected).all(dim=-1, keepdim=True)
        return info, valid

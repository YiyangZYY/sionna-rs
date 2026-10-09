"""Polar encoding and 5G NR Polar encoding with rate matching.

Follows 3GPP TS 38.212 sections 5.3.1 (Polar coding) and 5.4.1 (rate matching),
and `PolarEncoder` / `Polar5GEncoder` in Sionna 2.2.1's
`sionna/phy/fec/polar/encoding.py`. Plain PyTorch (kind a): `log2(n)` butterfly
XOR stages over `uint8`, plus precomputed index tables for 5G rate matching.
"""

import math
import warnings

import numpy as np
import torch
from torch import Tensor, nn

from sionna_rs.phy.fec.crc import CRCEncoder
from sionna_rs.phy.fec.polar.utils import generate_5g_ranking, is_pow2

# 3GPP TS 38.212 Table 5.4.1.1.1-1: sub-block interleaver permutation (32 blocks).
_SUBBLOCK_PERM = np.array([
    0, 1, 2, 4, 3, 5, 6, 7, 8, 16, 9, 17, 10, 18, 11, 19,
    12, 20, 13, 21, 14, 22, 15, 23, 24, 25, 26, 28, 27, 29, 30, 31,
], dtype=np.int64)

# 3GPP TS 38.212 Table 5.3.1.1-1: downlink input bit interleaver (K_IL_max = 164).
_INPUT_IL_TABLE = np.array([
    0, 2, 4, 7, 9, 14, 19, 20, 24, 25, 26, 28, 31, 34,
    42, 45, 49, 50, 51, 53, 54, 56, 58, 59, 61, 62, 65, 66, 67, 69,
    70, 71, 72, 76, 77, 81, 82, 83, 87, 88, 89, 91, 93, 95, 98, 101,
    104, 106, 108, 110, 111, 113, 115, 118, 119, 120, 122, 123, 126,
    127, 129, 132, 134, 138, 139, 140, 1, 3, 5, 8, 10, 15, 21, 27, 29,
    32, 35, 43, 46, 52, 55, 57, 60, 63, 68, 73, 78, 84, 90, 92, 94, 96,
    99, 102, 105, 107, 109, 112, 114, 116, 121, 124, 128, 130, 133,
    135, 141, 6, 11, 16, 22, 30, 33, 36, 44, 47, 64, 74, 79, 85, 97,
    100, 103, 117, 125, 131, 136, 142, 12, 17, 23, 37, 48, 75, 80, 86,
    137, 143, 13, 18, 38, 144, 39, 145, 40, 146, 41, 147, 148, 149,
    150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162,
    163,
], dtype=np.int64)


def subblock_interleave_indices(n: int) -> np.ndarray:
    """Sub-block interleaver indices for length `n` (multiple of 32), 38.212 5.4.1.1."""
    if n % 32 != 0:
        raise ValueError(f"subblock length must be a multiple of 32, got {n}")
    block = n // 32
    idx = np.arange(n, dtype=np.int64)
    return _SUBBLOCK_PERM[idx // block] * block + (idx % block)


def channel_interleave_indices(n: int) -> np.ndarray:
    """Triangular channel interleaver indices for length `n`, 38.212 5.4.1.3."""
    t = 0
    while t * (t + 1) // 2 < n:
        t += 1
    grid = np.full((t, t), -1, dtype=np.int64)
    pos = 0
    for i in range(t):
        for j in range(t - i):
            if pos < n:
                grid[i, j] = pos
                pos += 1
    out = np.empty(n, dtype=np.int64)
    pos = 0
    for j in range(t):
        for i in range(t - j):
            if grid[i, j] >= 0:
                out[pos] = grid[i, j]
                pos += 1
    return out


def input_interleave_indices(k: int) -> np.ndarray:
    """Downlink input bit interleaver indices for `k <= 164`, 38.212 5.3.1.1."""
    if k > 164:
        raise ValueError(f"input interleaver only defined for k <= 164, got {k}")
    shift = 164 - k
    return _INPUT_IL_TABLE[_INPUT_IL_TABLE >= shift] - shift


def polar_transform(x: Tensor) -> Tensor:
    """In-place Polar butterfly transform over the last dimension (`uint8`, mod 2)."""
    n = x.shape[-1]
    prefix = x.shape[:-1]
    stride = 1
    while stride < n:
        v = x.view(*prefix, n // (2 * stride), 2, stride)
        v[..., 0, :] ^= v[..., 1, :]
        stride *= 2
    return x


class PolarEncoder(nn.Module):
    """Polar encoder for frozen set `frozen_pos` and mother length `n` (power of 2).

    :param frozen_pos: 1-D integer indices of the `n - k` frozen bits (set to 0).
    :param n: codeword length (power of 2).
    :param check_input: verify inputs are binary on every call (off by default
        to avoid CPU-GPU sync).

    Input: `bits`, `[..., k]`. Output: `[..., n]`, same dtype and device.
    """

    def __init__(self, frozen_pos: np.ndarray, n: int, check_input: bool = False,
                 device: torch.device | str | None = None):
        super().__init__()
        n = int(n)
        frozen = np.asarray(frozen_pos, dtype=np.int64)
        if len(frozen) > n or not is_pow2(n):
            raise ValueError(f"invalid polar parameters len(frozen_pos)={len(frozen)}, n={n}")
        self.n = n
        self.frozen_pos = frozen
        self.info_pos = np.setdiff1d(np.arange(n, dtype=np.int64), frozen)
        self.k = len(self.info_pos)
        self.check_input = check_input
        self.register_buffer("_info_pos", torch.tensor(self.info_pos, dtype=torch.int64, device=device))

    def forward(self, bits: Tensor) -> Tensor:
        if bits.shape[-1] != self.k:
            raise ValueError(f"last dimension must be k={self.k}, got {bits.shape[-1]}")
        u = bits.reshape(-1, self.k)
        if self.check_input and not ((u == 0) | (u == 1)).all():
            raise ValueError("input bits must be binary (0 or 1)")
        x = torch.zeros((u.shape[0], self.n), dtype=torch.uint8, device=u.device)
        idx = self._info_pos.to(u.device).unsqueeze(0).expand(u.shape[0], -1)
        x.scatter_(1, idx, u.to(torch.uint8))
        polar_transform(x)
        return x.reshape(*bits.shape[:-1], self.n).to(bits.dtype)


def _select_5g_parameters(k: int, n: int, channel_type: str):
    """Computes `(crc_degree, n_polar, frozen_pos, idx_rm, idx_iil)` per 38.212."""
    if channel_type not in ("uplink", "downlink"):
        raise ValueError(f"channel_type must be 'uplink' or 'downlink', got {channel_type!r}")
    if n < k:
        raise ValueError(f"invalid coderate (>1): k={k}, n={n}")
    if not (18 <= n <= 1088) or k > 1013:
        raise ValueError(f"unsupported 5G Polar dimensions k={k}, n={n} (no segmentation)")

    if channel_type == "uplink":
        if k < 12:
            raise ValueError("k < 12 is not supported in 5G NR uplink Polar")
        if k <= 19:
            crc_pol, k_crc = "CRC6", 6
            warnings.warn(
                "3GPP 38.212 defines 3 parity-check bits for 12 <= k <= 19; "
                "ignored here, matching Sionna 2.2.1.",
                UserWarning,
                stacklevel=3,
            )
        else:
            crc_pol, k_crc = "CRC11", 11
    else:
        if k > 140 or not (25 <= n <= 576):
            raise ValueError(f"invalid downlink 5G Polar parameters k={k}, n={n}")
        crc_pol, k_crc = "CRC24C", 24

    k_polar = k + k_crc
    if k_polar > n:
        raise ValueError(f"k + crc_length ({k_polar}) exceeds n ({n})")

    # Mother code length N (3GPP TS 38.212 section 5.3.1).
    ceil_log2_n = math.ceil(math.log2(n))
    n1 = ceil_log2_n - 1 if (n <= (9 / 8) * (1 << (ceil_log2_n - 1)) and k_polar / n < 9 / 16) else ceil_log2_n
    n2 = math.ceil(math.log2(8 * k_polar))
    n_polar = 1 << max(min(n1, n2, 10), 5)

    # Pre-frozen bits from puncturing or shortening (3GPP TS 38.212 section 5.4.1.1).
    sub_il = subblock_interleave_indices(n_polar)
    prefrozen: list[int] = []
    if n < n_polar:
        if k_polar / n <= 7 / 16:  # puncturing
            prefrozen.extend(sub_il[:n_polar - n].tolist())
            t = math.ceil(3 / 4 * n_polar - n / 2) if n >= 3 * n_polar / 4 else math.ceil(9 / 16 * n_polar - n / 4)
            prefrozen.extend(range(t))
        else:  # shortening
            prefrozen.extend(sub_il[n:n_polar].tolist())

    ranking, _ = generate_5g_ranking(0, n_polar, sort=False)
    candidates = np.setdiff1d(ranking, np.unique(prefrozen), assume_unique=True)
    # Candidates remain in ascending reliability order; pick the k_polar most reliable.
    info_pos = np.sort(candidates[-k_polar:])
    frozen_pos = np.setdiff1d(np.arange(n_polar, dtype=np.int64), info_pos, assume_unique=True)

    # Circular-buffer rate matching (3GPP TS 38.212 section 5.4.1.2).
    if n >= n_polar:  # repetition
        c_matched = np.arange(n, dtype=np.int64) % n_polar
    elif k_polar / n <= 7 / 16:  # puncturing
        c_matched = np.arange(n, dtype=np.int64) + (n_polar - n)
    else:  # shortening
        c_matched = np.arange(n, dtype=np.int64)

    if channel_type == "uplink":
        idx_rm = sub_il[c_matched[channel_interleave_indices(n)]]
        idx_iil = None
    else:
        idx_rm = sub_il[c_matched]
        idx_iil = input_interleave_indices(k_polar)

    return crc_pol, n_polar, frozen_pos, idx_rm, idx_iil


class Polar5GEncoder(PolarEncoder):
    """5G NR Polar encoder with CRC, interleaving, and rate matching (38.212).

    Uplink (`UCI`) follows 3GPP TS 38.212; downlink (`DCI`) matches Sionna 2.2.1
    (omits all-one CRC init and RNTI scrambling). Code segmentation is not
    supported (`k <= 1013`, `n <= 1088`).

    Input: `bits`, `[..., k]`. Output: `[..., n]`, same dtype and device.
    """

    def __init__(self, k: int, n: int, channel_type: str = "uplink",
                 check_input: bool = False, device: torch.device | str | None = None):
        k, n = int(k), int(n)
        crc_pol, n_polar, frozen_pos, idx_rm, idx_iil = _select_5g_parameters(k, n, channel_type)
        super().__init__(frozen_pos, n_polar, check_input=check_input, device=device)

        self.channel_type = channel_type
        self.k_target, self.n_target = k, n
        self.k_polar, self.n_polar = self.k, self.n
        self.enc_crc = CRCEncoder(crc_pol, k=k, device=device)
        self.register_buffer("_idx_rm", torch.tensor(idx_rm, dtype=torch.int64, device=device))
        if idx_iil is not None:
            self.register_buffer("_idx_iil", torch.tensor(idx_iil, dtype=torch.int64, device=device))
        else:
            self._idx_iil = None

    def forward(self, bits: Tensor) -> Tensor:
        if bits.shape[-1] != self.k_target:
            raise ValueError(f"last dimension must be k={self.k_target}, got {bits.shape[-1]}")
        u = bits.reshape(-1, self.k_target)
        u_crc = self.enc_crc(u)
        if self._idx_iil is not None:
            u_crc = u_crc[:, self._idx_iil.to(u.device)]
        c = super().forward(u_crc)
        c_matched = c[:, self._idx_rm.to(c.device)]
        return c_matched.reshape(*bits.shape[:-1], self.n_target)

"""Polar code construction utilities.

Follows 3GPP TS 38.212 Table 5.3.1.2-1 and `sionna/phy/fec/polar/utils.py` in
Sionna 2.2.1: 5G reliability ranking, Kronecker transform matrix, Reed-Muller
code construction, and dense polar parity-check/generator matrices.
"""

from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"


def is_pow2(x: int) -> bool:
    """True iff `x` is a positive power of two."""
    return x > 0 and (x & (x - 1)) == 0


@lru_cache(maxsize=1)
def _ranking_table() -> np.ndarray:
    """The 5G NR reliability sequence `[1024, 2]`: `(rank, channel_index)`."""
    return np.loadtxt(DATA / "polar_5G.csv", delimiter=";", dtype=np.int64)


def generate_5g_ranking(k: int, n: int, sort: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Frozen and information bit positions of the 5G NR Polar code (3GPP TS
    38.212 Table 5.3.1.2-1).

    :param k: information bits per codeword (`0 <= k <= n`).
    :param n: codeword length, a power of two in `32..1024`.
    :param sort: sort both returned arrays in ascending index order; if False,
        they stay in ascending reliability order.

    Returns `(frozen_pos, info_pos)` with shapes `[n - k]` and `[k]`.
    """
    if not isinstance(k, int) or not isinstance(n, int):
        raise TypeError("k and n must be int")
    if not isinstance(sort, bool):
        raise TypeError("sort must be bool")
    if not (0 <= k <= 1024) or not (32 <= n <= 1024) or k > n or not is_pow2(n):
        raise ValueError(f"invalid 5G polar parameters k={k}, n={n}")

    table = _ranking_table()
    # Keep channels 0..n-1, ordered by ascending reliability (column 0).
    sub = table[table[:, 1] < n]
    order = sub[np.argsort(sub[:, 0]), 1]
    frozen_pos = order[:n - k].copy()
    info_pos = order[n - k:].copy()
    if sort:
        frozen_pos.sort()
        info_pos.sort()
    return frozen_pos, info_pos


def generate_polar_transform_mat(n_lift: int) -> np.ndarray:
    """The `[2^n_lift, 2^n_lift]` Kronecker power of `[[1, 0], [1, 1]]`."""
    if not isinstance(n_lift, int) or not (0 <= n_lift < 20):
        raise ValueError(f"n_lift must be an int in 0..19, got {n_lift}")
    kernel = np.array([[1, 0], [1, 1]], dtype=np.int64)
    mat = np.array([[1]], dtype=np.int64)
    for _ in range(n_lift):
        mat = np.kron(mat, kernel)
    return mat


def generate_rm_code(r: int, m: int) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """Frozen and information positions of the `(r, m)` Reed-Muller code.

    Freezes every row index `i` of Hamming weight `< m - r`.
    Returns `(frozen_pos, info_pos, n, k, d_min)`.
    """
    if not isinstance(r, int) or not isinstance(m, int):
        raise TypeError("r and m must be int")
    if not (0 <= r <= m):
        raise ValueError(f"require 0 <= r <= m, got r={r}, m={m}")

    n = 1 << m
    d_min = 1 << (m - r)
    k = sum(comb(m, i) for i in range(r + 1))
    weights = np.array([i.bit_count() for i in range(n)], dtype=np.int64)
    frozen = weights < (m - r)
    idx = np.arange(n, dtype=np.int64)
    return idx[frozen], idx[~frozen], n, k, d_min


def generate_dense_polar(frozen_pos: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Dense parity-check `[n - k, n]` and generator `[k, n]` matrices of a
    Polar code (Goela et al., Lemma 1)."""
    n = int(n)
    frozen = np.asarray(frozen_pos)
    if not np.issubdtype(frozen.dtype, np.integer):
        raise TypeError("frozen_pos must contain integers")
    if len(frozen) > n or not is_pow2(n):
        raise ValueError(f"invalid polar parameters len(frozen_pos)={len(frozen)}, n={n}")

    info = np.setdiff1d(np.arange(n, dtype=np.int64), frozen)
    g_full = generate_polar_transform_mat(n.bit_length() - 1)
    gm = g_full[info, :]
    pcm = g_full[:, frozen].T.copy()
    return pcm, gm

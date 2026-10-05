"""The 5G NR LDPC codes: choosing a base graph and a lifting size, and lifting
the base graph to a parity-check matrix.

Follows 3GPP TS 38.212 sections 5.2.2 and 5.3.2, and `_sel_basegraph`,
`_sel_lifting`, `_load_basegraph` and `_lift_basegraph` of `LDPC5GEncoder` in
Sionna 2.2.1's `sionna/phy/fec/ldpc/encoding.py`.

A base graph is a small matrix of shifts: -1 for an all-zero block, otherwise
the Z x Z identity with its columns shifted by `shift mod Z`. Lifting replaces
every entry by its block. The tables are in `data/` (38.212 Tables 5.3.2-2 and
5.3.2-3).
"""

import csv
from functools import cache
from importlib.resources import files

import torch
from torch import Tensor

# Lifting sizes Z, by set index i_LS (38.212 Table 5.3.2-1).
LIFTING_SETS = [
    [2, 4, 8, 16, 32, 64, 128, 256],
    [3, 6, 12, 24, 48, 96, 192, 384],
    [5, 10, 20, 40, 80, 160, 320],
    [7, 14, 28, 56, 112, 224],
    [9, 18, 36, 72, 144, 288],
    [11, 22, 44, 88, 176, 352],
    [13, 26, 52, 104, 208],
    [15, 30, 60, 120, 240],
]

# Rows x columns of each base graph.
SHAPES = {"bg1": (46, 68), "bg2": (42, 52)}


def select_base_graph(k: int, coderate: float, bg: str | None = None) -> str:
    """The base graph for `k` information bits at `coderate` (38.212 section
    7.2.2), or `bg` after checking that it can carry them."""
    if bg is None:
        if k <= 292 or (k <= 3824 and coderate <= 0.67) or coderate <= 0.25:
            bg = "bg2"
        else:
            bg = "bg1"
    elif bg not in ("bg1", "bg2"):
        raise ValueError(f"the base graph must be bg1, bg2 or None, got {bg!r}")
    if bg == "bg1" and k > 8448:
        raise ValueError(f"base graph 1 carries at most 8448 bits, got k={k}")
    if bg == "bg2" and k > 3840:
        raise ValueError(f"base graph 2 carries at most 3840 bits, got k={k}")
    if bg == "bg1" and coderate < 1 / 3:
        raise ValueError("base graph 1 needs a coderate of at least 1/3 "
                         "(repetition is not supported)")
    if bg == "bg2" and coderate < 1 / 5:
        raise ValueError("base graph 2 needs a coderate of at least 1/5 "
                         "(repetition is not supported)")
    return bg


def select_lifting(k: int, bg: str) -> tuple[int, int, int]:
    """`(z, i_ls, k_b)`: the smallest lifting size Z with k_b * Z >= k (38.212
    section 5.2.2), its set index, and the number of systematic columns.

    One code block (no segmentation, no extra CRC), so K' is `k`. Z is chosen
    with the k_b of the spec (fewer columns for small `k` in base graph 2), but
    the code always has 22 (base graph 1) or 10 (base graph 2) systematic
    columns; the unused ones carry filler bits.
    """
    if bg == "bg1":
        k_b = 22
    else:
        k_b = 10 if k > 640 else 9 if k > 560 else 8 if k > 192 else 6
    # Every lifting size appears in exactly one set, so the smallest is unique.
    z, i_ls = min((z, i) for i, zs in enumerate(LIFTING_SETS) for z in zs if k_b * z >= k)
    return z, i_ls, 22 if bg == "bg1" else 10


@cache
def _table(bg: str) -> list[tuple[int, int, list[int]]]:
    """`(row, column, shifts for i_LS = 0..7)` for every non-zero block."""
    text = files("sionna_rs.phy.fec.ldpc").joinpath(f"data/5G_{bg}.csv").read_text()
    entries, row = [], None
    for line in list(csv.reader(text.splitlines(), delimiter=";"))[2:]:
        if line[0].strip():
            row = int(line[0])
        entries.append((row, int(line[1]), [int(v) for v in line[2:10]]))
    return entries


def base_graph(bg: str, i_ls: int) -> Tensor:
    """The base graph's shifts for set index `i_ls`, -1 for all-zero blocks."""
    if not 0 <= i_ls <= 7:
        raise ValueError(f"i_ls must be in 0..7, got {i_ls}")
    bm = torch.full(SHAPES[bg], -1, dtype=torch.int64)
    for row, col, shifts in _table(bg):
        bm[row, col] = shifts[i_ls]
    return bm


def lift(bm: Tensor, z: int) -> tuple[Tensor, Tensor]:
    """The ones of the lifted matrix, as `(rows, cols)`: block (r, c) with
    shift s has a one at row r*Z + i, column c*Z + (i + s) mod Z."""
    r, c = torch.nonzero(bm >= 0, as_tuple=True)
    i = torch.arange(z)
    rows = (r[:, None] * z + i).flatten()
    cols = (c[:, None] * z + (i + bm[r, c][:, None]) % z).flatten()
    return rows, cols

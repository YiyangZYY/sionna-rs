"""Sparse 0/1 matrices as padded rows of column indices, so that a product with
a vector, or a gather along a row, is one indexing operation.

Follows `_mat_to_ind` in Sionna 2.2.1's `sionna/phy/fec/ldpc/encoding.py` and
`_build_padded_indices` in `decoding.py`.
"""

import torch
import torch.nn.functional as F
from torch import Tensor


def padded_rows(rows: Tensor, cols: Tensor, num_rows: int, pad: int) -> Tensor:
    """`[num_rows, max row length]`: each row's column indices in increasing
    order, then `pad` up to the longest row's length."""
    # Sort by row, then by column: two stable sorts, the minor key first.
    order = torch.argsort(cols, stable=True)
    order = order[torch.argsort(rows[order], stable=True)]
    rows, cols = rows[order], cols[order]
    counts = torch.bincount(rows, minlength=num_rows)
    width = int(counts.max()) if num_rows else 0
    first = torch.cumsum(counts, 0) - counts
    index = torch.full((num_rows, width), pad, dtype=torch.int64)
    index[rows, torch.arange(len(rows)) - first[rows]] = cols
    return index


def matmul(index: Tensor, v: Tensor) -> Tensor:
    """`M @ v` over the integers for each row of `v` (`[batch, m]`), with M
    given as `padded_rows(..., pad=m)`: the padding picks an appended zero."""
    return F.pad(v, (0, 1))[:, index].sum(-1)

"""Bit and block error counts and rates.

Follows `sionna/phy/utils/metrics.py` in Sionna 2.2.1 (kind a, plain PyTorch).
"""

import torch
from torch import Tensor

__all__ = [
    "compute_ber",
    "compute_ser",
    "compute_bler",
    "count_errors",
    "count_block_errors",
]


def _check(b: Tensor, b_hat: Tensor) -> Tensor:
    """Checks the shapes agree and returns `b_hat` in `b`'s dtype."""
    if b.shape != b_hat.shape:
        raise ValueError(f"inputs must have the same shape, got {tuple(b.shape)} and {tuple(b_hat.shape)}")
    if b.numel() == 0:
        raise ValueError("inputs must not be empty")
    return b_hat.to(b.dtype)


def count_errors(b: Tensor, b_hat: Tensor) -> Tensor:
    """Number of differing elements, as a scalar `int64` tensor."""
    return torch.ne(b, _check(b, b_hat)).to(torch.int64).sum()


def count_block_errors(b: Tensor, b_hat: Tensor) -> Tensor:
    """Number of blocks (rows along the last axis) with at least one error."""
    return torch.ne(b, _check(b, b_hat)).any(dim=-1).to(torch.int64).sum()


def compute_ber(b: Tensor, b_hat: Tensor, dtype: torch.dtype = torch.float64) -> Tensor:
    """Bit error rate: the fraction of differing elements."""
    return torch.ne(b, _check(b, b_hat)).to(dtype).mean()


def compute_ser(s: Tensor, s_hat: Tensor, dtype: torch.dtype = torch.float64) -> Tensor:
    """Symbol error rate: the fraction of differing symbols."""
    return compute_ber(s, s_hat, dtype)


def compute_bler(b: Tensor, b_hat: Tensor, dtype: torch.dtype = torch.float64) -> Tensor:
    """Block error rate: the fraction of blocks with at least one error."""
    return torch.ne(b, _check(b, b_hat)).any(dim=-1).to(dtype).mean()

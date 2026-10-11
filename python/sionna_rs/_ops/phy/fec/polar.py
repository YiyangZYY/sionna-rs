"""Polar decoding as PyTorch custom operations: `sionna_rs::polar_decode_sc`,
`sionna_rs::polar_decode_scl` and `sionna_rs::polar_decode_bp`.

Registered with `torch.library.custom_op`, so they work with `torch.compile`.
They have no gradients: the decoders call them only when none is needed, and
decode in PyTorch otherwise. PyTorch allocates every output; the engine
(`_native.phy.fec.polar`) only writes into it.

Every operation takes `[batch, n]` channel logits and the code's frozen mask,
`[n]` `torch.uint8` (1 where frozen), from `frozen_mask`. The engine runs on
CPU only, for now: `runs` says when.
"""

import numpy as np
import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import aligned, raw

_polar = _native.phy.fec.polar


def frozen_mask(frozen_pos: np.ndarray, n: int) -> Tensor:
    """The `[n]` `uint8` mask of the frozen positions `frozen_pos`."""
    mask = torch.zeros(n, dtype=torch.uint8)
    mask[torch.as_tensor(np.asarray(frozen_pos, dtype=np.int64))] = 1
    return mask


def runs(llr: Tensor) -> bool:
    """Whether the engine decodes these inputs: `[batch, n]` on CPU, in single
    or double precision, with n at least 2. A GPU decodes in PyTorch."""
    return (llr.device.type == "cpu" and llr.dtype in (torch.float32, torch.float64)
            and llr.dim() == 2 and llr.shape[1] >= 2)


@torch.library.custom_op("sionna_rs::polar_decode_sc", mutates_args=())
def _decode_sc(llr: Tensor, frozen: Tensor, llr_max: float) -> Tensor:
    batch, n = llr.shape
    u_hat = torch.empty_like(llr)
    if batch == 0:
        return u_hat
    llr, frozen = aligned(llr), aligned(frozen)
    _polar.decode_sc(u_hat.data_ptr(), llr.data_ptr(), frozen.data_ptr(), batch, n, llr_max,
                     *raw(llr))
    return u_hat


@_decode_sc.register_fake
def _(llr, frozen, llr_max):
    return torch.empty_like(llr)


@torch.library.custom_op("sionna_rs::polar_decode_scl", mutates_args=())
def _decode_scl(llr: Tensor, frozen: Tensor, list_size: int,
                llr_max: float) -> tuple[Tensor, Tensor]:
    batch, n = llr.shape
    u_hat = llr.new_empty(batch, list_size, n, dtype=torch.uint8)
    pm = llr.new_empty(batch, list_size)
    if batch == 0:
        return u_hat, pm
    llr, frozen = aligned(llr), aligned(frozen)
    _polar.decode_scl(u_hat.data_ptr(), pm.data_ptr(), llr.data_ptr(), frozen.data_ptr(),
                      batch, n, list_size, llr_max, *raw(llr))
    return u_hat, pm


@_decode_scl.register_fake
def _(llr, frozen, list_size, llr_max):
    batch, n = llr.shape
    return llr.new_empty(batch, list_size, n, dtype=torch.uint8), llr.new_empty(batch, list_size)


@torch.library.custom_op("sionna_rs::polar_decode_bp", mutates_args=())
def _decode_bp(llr: Tensor, frozen: Tensor, num_iter: int, llr_max: float) -> Tensor:
    batch, n = llr.shape
    u_llr = torch.empty_like(llr)
    if batch == 0:
        return u_llr
    llr, frozen = aligned(llr), aligned(frozen)
    _polar.decode_bp(u_llr.data_ptr(), llr.data_ptr(), frozen.data_ptr(), batch, n, num_iter,
                     llr_max, *raw(llr))
    return u_llr


@_decode_bp.register_fake
def _(llr, frozen, num_iter, llr_max):
    return torch.empty_like(llr)


def _check(llr: Tensor, frozen: Tensor) -> None:
    if llr.dim() != 2 or frozen.shape != (llr.shape[1],) or frozen.dtype != torch.uint8:
        raise ValueError("llr must be [batch, n] and frozen an [n] uint8 mask")


def decode_sc(llr: Tensor, frozen: Tensor, llr_max: float) -> Tensor:
    """`[batch, n]` logits to the `[batch, n]` SC-decided bits of u (0 where
    frozen), as `llr`'s dtype."""
    _check(llr, frozen)
    return _decode_sc(llr, frozen, llr_max)


def decode_scl(llr: Tensor, frozen: Tensor, list_size: int,
               llr_max: float) -> tuple[Tensor, Tensor]:
    """`[batch, n]` logits to `list_size` Fast-SCL candidates, best first: their
    bits of u, `[batch, list_size, n]` `uint8`, and their path metrics,
    `[batch, list_size]`."""
    _check(llr, frozen)
    if list_size < 1:
        raise ValueError(f"list_size must be at least 1, got {list_size}")
    return _decode_scl(llr, frozen, list_size, llr_max)


def decode_bp(llr: Tensor, frozen: Tensor, num_iter: int, llr_max: float) -> Tensor:
    """`[batch, n]` logits to the `[batch, n]` logits of u after `num_iter` BP
    iterations."""
    _check(llr, frozen)
    return _decode_bp(llr, frozen, num_iter, llr_max)

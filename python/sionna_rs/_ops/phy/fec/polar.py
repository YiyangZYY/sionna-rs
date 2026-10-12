"""Polar decoding as PyTorch custom operations: `sionna_rs::polar_decode_sc`,
`sionna_rs::polar_decode_scl` and `sionna_rs::polar_decode_bp`.

Registered with `torch.library.custom_op`, so they work with `torch.compile`.
They have no gradients: the decoders call them only when none is needed, and
decode in PyTorch otherwise. PyTorch allocates every output and GPU work
buffer; the engine (`_native.phy.fec.polar`) only writes into them.

Every operation takes `[batch, n]` channel logits and the code's frozen mask,
`[n]` `torch.uint8` (1 where frozen), from `frozen_mask`. On a GPU, SC and BP
pad the batch to a multiple of `CUDA_BLOCK` rows and run in single precision
for power-of-two `n >= 16`.
"""

import numpy as np
import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops import launch
from sionna_rs._ops.launch import aligned, padded, raw

_polar = _native.phy.fec.polar
MIN_CUDA_N = 16
MAX_CUDA_LIST_SIZE = 32


def frozen_mask(frozen_pos: np.ndarray, n: int) -> Tensor:
    """The `[n]` `uint8` mask of the frozen positions `frozen_pos`."""
    mask = torch.zeros(n, dtype=torch.uint8)
    mask[torch.as_tensor(np.asarray(frozen_pos, dtype=np.int64))] = 1
    return mask


def runs(llr: Tensor, list_size: int | None = None) -> bool:
    """Whether the engine decodes these inputs: `[batch, n]` on CPU in single
    or double precision (`n >= 2`), or on GPU in a CUDA build in single
    precision with `n >= 16` (and power-of-two `list_size <= 32` for SCL)."""
    if llr.dim() != 2 or llr.shape[1] < 2:
        return False
    if llr.device.type == "cpu":
        return llr.dtype in (torch.float32, torch.float64)
    if not (llr.device.type == "cuda" and _native.HAS_CUDA
            and llr.dtype == torch.float32 and llr.shape[1] >= MIN_CUDA_N):
        return False
    if list_size is not None:
        return 1 <= list_size <= MAX_CUDA_LIST_SIZE and (list_size & (list_size - 1)) == 0
    return True


@torch.library.custom_op("sionna_rs::polar_decode_sc", mutates_args=())
def _decode_sc(llr: Tensor, frozen: Tensor, llr_max: float) -> Tensor:
    batch, n = llr.shape
    if batch == 0:
        return torch.empty_like(llr)
    rows = launch.block_rows(llr)
    llr = padded(aligned(llr))
    frozen = aligned(frozen)
    padded_batch = llr.shape[0]
    u_hat = torch.empty_like(llr)
    work = llr.new_empty(4 * n * padded_batch) if rows > 1 else llr.new_empty(0)
    _polar.decode_sc(u_hat.data_ptr(), llr.data_ptr(), frozen.data_ptr(),
                     work.data_ptr() if rows > 1 else 0, padded_batch, n, llr_max, *raw(llr))
    return u_hat[:batch]


@_decode_sc.register_fake
def _(llr, frozen, llr_max):
    return torch.empty_like(llr)


@torch.library.custom_op("sionna_rs::polar_decode_scl", mutates_args=())
def _decode_scl(llr: Tensor, frozen: Tensor, tape: Tensor | None, list_size: int,
                llr_max: float) -> tuple[Tensor, Tensor]:
    batch, n = llr.shape
    if batch == 0:
        return (llr.new_empty(0, list_size, n, dtype=torch.uint8),
                llr.new_empty(0, list_size))
    rows = launch.block_rows(llr)
    llr = padded(aligned(llr))
    frozen = aligned(frozen)
    padded_batch = llr.shape[0]
    u_hat = llr.new_empty(padded_batch, list_size, n, dtype=torch.uint8)
    pm = llr.new_empty(padded_batch, list_size)
    if rows > 1:
        assert tape is not None, "GPU SCL decoding requires a precomputed tape tensor"
        tape = aligned(tape)
        tape_len = tape.shape[0]
        work = llr.new_empty((8 * list_size * n + n + 3 * list_size) * padded_batch)
        tape_ptr, work_ptr = tape.data_ptr(), work.data_ptr()
    else:
        tape_len, tape_ptr, work_ptr = 0, 0, 0
    _polar.decode_scl(u_hat.data_ptr(), pm.data_ptr(), llr.data_ptr(), frozen.data_ptr(),
                      tape_ptr, tape_len, work_ptr, padded_batch, n, list_size, llr_max, *raw(llr))
    return u_hat[:batch], pm[:batch]


@_decode_scl.register_fake
def _(llr, frozen, tape, list_size, llr_max):
    batch, n = llr.shape
    return llr.new_empty(batch, list_size, n, dtype=torch.uint8), llr.new_empty(batch, list_size)


@torch.library.custom_op("sionna_rs::polar_decode_bp", mutates_args=())
def _decode_bp(llr: Tensor, frozen: Tensor, num_iter: int, llr_max: float) -> Tensor:
    batch, n = llr.shape
    if batch == 0:
        return torch.empty_like(llr)
    rows = launch.block_rows(llr)
    llr = padded(aligned(llr))
    frozen = aligned(frozen)
    padded_batch = llr.shape[0]
    u_llr = torch.empty_like(llr)
    stages = n.bit_length() - 1
    work = llr.new_empty((2 * stages + 1) * n * padded_batch) if rows > 1 else llr.new_empty(0)
    _polar.decode_bp(u_llr.data_ptr(), llr.data_ptr(), frozen.data_ptr(),
                     work.data_ptr() if rows > 1 else 0, padded_batch, n, num_iter,
                     llr_max, *raw(llr))
    return u_llr[:batch]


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
               llr_max: float, tape: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """`[batch, n]` logits to `list_size` Fast-SCL candidates, best first: their
    bits of u, `[batch, list_size, n]` `uint8`, and their path metrics,
    `[batch, list_size]`."""
    _check(llr, frozen)
    if list_size < 1:
        raise ValueError(f"list_size must be at least 1, got {list_size}")
    return _decode_scl(llr, frozen, tape, list_size, llr_max)


def decode_bp(llr: Tensor, frozen: Tensor, num_iter: int, llr_max: float) -> Tensor:
    """`[batch, n]` logits to the `[batch, n]` logits of u after `num_iter` BP
    iterations."""
    _check(llr, frozen)
    return _decode_bp(llr, frozen, num_iter, llr_max)

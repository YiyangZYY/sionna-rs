"""Ordered-statistics decoding as a PyTorch custom operation:
`sionna_rs::linear_decode_osd`.

Registered with `torch.library.custom_op`, so it works with `torch.compile`.
It has no gradient (its output is bits). PyTorch allocates the output and GPU
work buffers; the engine (`_native.phy.fec.linear`) only writes into them.
Runs on CPU in single or double precision, or on GPU (CUDA build) in single
precision for orders `t <= 4`.
"""

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops import launch
from sionna_rs._ops.launch import aligned, padded, raw

_linear = _native.phy.fec.linear
MAX_CUDA_ORDER = 4


def runs(llr: Tensor, t: int = 0) -> bool:
    """Whether the engine takes `llr`: `[batch, n]` on CPU (f32/f64) or on GPU
    in a CUDA build (f32, `0 <= t <= 4`)."""
    if llr.dim() != 2:
        return False
    if llr.device.type == "cpu":
        return llr.dtype in (torch.float32, torch.float64)
    return (llr.device.type == "cuda" and _native.HAS_CUDA
            and llr.dtype == torch.float32 and 0 <= t <= MAX_CUDA_ORDER)


@torch.library.custom_op("sionna_rs::linear_decode_osd", mutates_args=())
def _decode_osd(llr: Tensor, gm: Tensor, t: int) -> Tensor:
    batch, n = llr.shape
    k = gm.shape[0]
    if batch == 0:
        return torch.empty_like(llr)
    rows = launch.block_rows(llr)
    llr = padded(aligned(llr))
    gm = aligned(gm.to(llr.device))
    padded_batch = llr.shape[0]
    c_hat = torch.empty_like(llr)
    if rows > 1:
        order = llr.clamp(-100.0, 100.0).abs().argsort(dim=-1, descending=True, stable=True)
        order = aligned(order.to(torch.int32))
        words = (n + 31) // 32
        work_i = llr.new_empty(((k + 3) * words + k) * padded_batch, dtype=torch.int32)
        work_f = llr.new_empty(n * padded_batch)
        ord_ptr, wi_ptr, wf_ptr = order.data_ptr(), work_i.data_ptr(), work_f.data_ptr()
    else:
        ord_ptr = wi_ptr = wf_ptr = 0
    _linear.decode_osd(c_hat.data_ptr(), llr.data_ptr(), gm.data_ptr(), ord_ptr, wi_ptr, wf_ptr,
                       padded_batch, k, n, t, *raw(llr))
    return c_hat[:batch]


@_decode_osd.register_fake
def _(llr, gm, t):
    return torch.empty_like(llr)


def decode_osd(llr: Tensor, gm: Tensor, t: int) -> Tensor:
    """`[batch, n]` logits to the `[batch, n]` OSD codewords of the code with
    generator matrix `gm` (`[k, n]` `torch.uint8`), order `t`."""
    if llr.dim() != 2 or gm.dim() != 2 or gm.shape[1] != llr.shape[1] or gm.dtype != torch.uint8:
        raise ValueError("llr must be [batch, n] and gm a [k, n] uint8 tensor")
    if t < 0:
        raise ValueError(f"t must be non-negative, got {t}")
    return _decode_osd(llr, gm, t)

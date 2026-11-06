"""Ordered-statistics decoding as a PyTorch custom operation:
`sionna_rs::linear_decode_osd`.

Registered with `torch.library.custom_op`, so it works with `torch.compile`.
It has no gradient (its output is bits). PyTorch allocates the output; the
engine (`_native.phy.fec.linear`) only writes into it. CPU only, in single
or double precision; there are no GPU kernels yet.
"""

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import aligned, raw

_linear = _native.phy.fec.linear


def runs(llr: Tensor) -> bool:
    """Whether the engine takes `llr`: `[batch, n]` on CPU, float32 or float64."""
    return (llr.dim() == 2 and llr.device.type == "cpu"
            and llr.dtype in (torch.float32, torch.float64))


@torch.library.custom_op("sionna_rs::linear_decode_osd", mutates_args=())
def _decode_osd(llr: Tensor, gm: Tensor, t: int) -> Tensor:
    batch, n = llr.shape
    c_hat = torch.empty_like(llr)
    llr, gm = aligned(llr), aligned(gm)
    _linear.decode_osd(c_hat.data_ptr(), llr.data_ptr(), gm.data_ptr(), batch, gm.shape[0], n, t,
                       *raw(llr))
    return c_hat


@_decode_osd.register_fake
def _(llr, gm, t):
    return torch.empty_like(llr)


def decode_osd(llr: Tensor, gm: Tensor, t: int) -> Tensor:
    """`[batch, n]` logits to the `[batch, n]` OSD codewords of the code with
    generator matrix `gm` (`[k, n]` `torch.uint8` on CPU), order `t`."""
    if (llr.dim() != 2 or gm.dim() != 2 or gm.shape[1] != llr.shape[1]
            or gm.dtype != torch.uint8 or gm.device.type != "cpu"):
        raise ValueError("llr must be [batch, n] and gm a [k, n] uint8 CPU tensor")
    if t < 0:
        raise ValueError(f"t must be non-negative, got {t}")
    return _decode_osd(llr, gm, t)

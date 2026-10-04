"""The demapper as PyTorch custom operations: `sionna_rs::demap` and its
gradient, `sionna_rs::demap_grad`.

Registered with `torch.library.custom_op`, so they work with autograd,
`torch.compile` and CUDA graphs. PyTorch allocates every output; the engine
(`_native.phy.mapping`) only writes into it, on PyTorch's current stream.

Both operations take real tensors: `y` as `[n, 2]` (`torch.view_as_real`),
`no` as `[n]`, `points` as `[2**k, 2]`. `demap` below turns Sionna's shapes into
these.
"""

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import aligned, padded, raw

_mapping = _native.phy.mapping


def _num_bits(points: Tensor) -> int:
    return points.shape[0].bit_length() - 1


@torch.library.custom_op("sionna_rs::demap", mutates_args=())
def _demap(y: Tensor, no: Tensor, points: Tensor, maxlog: bool) -> Tensor:
    n, k = y.shape[0], _num_bits(points)
    if n == 0:
        return y.new_empty(0, k)
    y, no, points = padded(aligned(y)), padded(aligned(no), fill=1.0), aligned(points)
    llr = torch.empty(y.shape[0], k, dtype=y.dtype, device=y.device)
    _mapping.demap(llr.data_ptr(), y.data_ptr(), no.data_ptr(), points.data_ptr(),
                   y.shape[0], k, maxlog, *raw(y))
    return llr[:n]


@_demap.register_fake
def _(y, no, points, maxlog):
    return y.new_empty(y.shape[0], _num_bits(points))


@torch.library.custom_op("sionna_rs::demap_grad", mutates_args=())
def _demap_grad(grad_llr: Tensor, y: Tensor, no: Tensor, points: Tensor,
                maxlog: bool) -> tuple[Tensor, Tensor]:
    n, k = y.shape[0], _num_bits(points)
    if n == 0:
        return torch.empty_like(y), torch.empty_like(no)
    grad_llr, y = padded(aligned(grad_llr)), padded(aligned(y))
    no, points = padded(aligned(no), fill=1.0), aligned(points)
    grad_y, grad_no = torch.empty_like(y), torch.empty_like(no)
    _mapping.demap_grad(grad_y.data_ptr(), grad_no.data_ptr(), grad_llr.data_ptr(),
                        y.data_ptr(), no.data_ptr(), points.data_ptr(),
                        y.shape[0], k, maxlog, *raw(y))
    return grad_y[:n], grad_no[:n]


@_demap_grad.register_fake
def _(grad_llr, y, no, points, maxlog):
    return torch.empty_like(y), torch.empty_like(no)


def _setup_context(ctx, inputs, output):
    y, no, points, maxlog = inputs
    ctx.save_for_backward(y, no, points)
    ctx.maxlog = maxlog


def _backward(ctx, grad_llr):
    y, no, points = ctx.saved_tensors
    grad_y, grad_no = _demap_grad(grad_llr, y, no, points, ctx.maxlog)
    return grad_y, grad_no, None, None


torch.library.register_autograd("sionna_rs::demap", _backward,
                                setup_context=_setup_context)


def runs(y: Tensor, points: Tensor) -> bool:
    """Whether the engine runs `demap` for these inputs: on CPU up to 16 bits
    per symbol; on a GPU only in a build with the kernels, in single
    precision, and for 2, 4, 6 or 8 bits (the kernels handle bits in pairs).
    The engine checks the same again and refuses the rest."""
    k = _num_bits(points)
    if y.device.type == "cpu":
        return 1 <= k <= 16
    return (y.device.type == "cuda" and _native.HAS_CUDA and y.dtype == torch.complex64
            and k in (2, 4, 6, 8))


def demap(y: Tensor, no: Tensor, points: Tensor, maxlog: bool) -> Tensor:
    """LLRs in Sionna's shapes: `y` `[..., n]` complex, `no` broadcastable to
    `y`, `points` `[2**k]` complex; returns `[..., n * k]` real."""
    if not (y.is_complex() and points.is_complex()):
        raise TypeError("y and the constellation points must be complex")
    if y.dtype != points.dtype or no.dtype != y.real.dtype:
        raise TypeError(f"y ({y.dtype}), no ({no.dtype}) and the points ({points.dtype}) "
                        f"must have the same precision")
    k = _num_bits(points)
    if points.shape != (2**k,):
        raise ValueError(f"the constellation must have 2**k points, got {list(points.shape)}")

    # `expand` keeps the broadcast of `no` inside the autograd graph, so its
    # gradient is summed back to its own shape.
    n = y.numel()
    llr = _demap(torch.view_as_real(y.reshape(n)), no.expand(y.shape).reshape(n),
                 torch.view_as_real(points), maxlog)
    return llr.reshape(*y.shape[:-1], y.shape[-1] * k)

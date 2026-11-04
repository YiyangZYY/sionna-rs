"""Convolutional codes as PyTorch custom operations: `sionna_rs::conv_encode`,
`sionna_rs::conv_decode_viterbi` and `sionna_rs::conv_decode_bcjr`.

Registered with `torch.library.custom_op`, so they work with `torch.compile`.
They have no gradients: the decoders call them only when none is needed, and
decode in PyTorch otherwise. PyTorch allocates every output; the engine
(`_native.phy.fec.conv`) only writes into it.

Every operation takes the trellis as two `[ns, 2]` `torch.int32` tables,
`to_nodes` and `op_by_fromnode` (`sionna_rs.phy.fec.conv.utils.Trellis`), and
runs on CPU in single or double precision; there are no GPU kernels yet.
"""

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import aligned, raw

_conv = _native.phy.fec.conv


def runs(x: Tensor) -> bool:
    """Whether the engine takes `x`: `[batch, length]` on CPU, float32 or float64."""
    return x.dim() == 2 and x.device.type == "cpu" and x.dtype in (torch.float32, torch.float64)


def _tables(to_nodes: Tensor, op_by_fromnode: Tensor) -> tuple[Tensor, Tensor]:
    if (to_nodes.dtype != torch.int32 or op_by_fromnode.dtype != torch.int32
            or to_nodes.dim() != 2 or to_nodes.shape[1] != 2
            or op_by_fromnode.shape != to_nodes.shape):
        raise ValueError("to_nodes and op_by_fromnode must be [ns, 2] int32 tables")
    return aligned(to_nodes.cpu()), aligned(op_by_fromnode.cpu())


@torch.library.custom_op("sionna_rs::conv_encode", mutates_args=())
def _encode(bits: Tensor, to_nodes: Tensor, op_by_fromnode: Tensor, conv_n: int,
            num_term: int) -> Tensor:
    batch, k = bits.shape
    num_syms = k + num_term
    cw = bits.new_empty(batch, num_syms * conv_n)
    bits = aligned(bits)
    _conv.encode(cw.data_ptr(), bits.data_ptr(), to_nodes.data_ptr(), op_by_fromnode.data_ptr(),
                 batch, to_nodes.shape[0], conv_n, num_syms, num_term, *raw(bits))
    return cw


@_encode.register_fake
def _(bits, to_nodes, op_by_fromnode, conv_n, num_term):
    return bits.new_empty(bits.shape[0], (bits.shape[1] + num_term) * conv_n)


@torch.library.custom_op("sionna_rs::conv_decode_viterbi", mutates_args=())
def _decode_viterbi(y: Tensor, to_nodes: Tensor, op_by_fromnode: Tensor, conv_n: int,
                    hard: bool, terminate: bool) -> Tensor:
    batch, n = y.shape
    num_syms = n // conv_n
    u_hat = y.new_empty(batch, num_syms)
    y = aligned(y)
    _conv.decode_viterbi(u_hat.data_ptr(), y.data_ptr(), to_nodes.data_ptr(),
                         op_by_fromnode.data_ptr(), batch, to_nodes.shape[0], conv_n, num_syms,
                         hard, terminate, *raw(y))
    return u_hat


@_decode_viterbi.register_fake
def _(y, to_nodes, op_by_fromnode, conv_n, hard, terminate):
    return y.new_empty(y.shape[0], y.shape[1] // conv_n)


@torch.library.custom_op("sionna_rs::conv_decode_bcjr", mutates_args=())
def _decode_bcjr(y: Tensor, llr_a: Tensor, to_nodes: Tensor, op_by_fromnode: Tensor,
                 conv_n: int, algorithm: str, terminate: bool) -> Tensor:
    batch, n = y.shape
    num_syms = n // conv_n
    llr = y.new_empty(batch, num_syms)
    y, llr_a = aligned(y), aligned(llr_a)
    _conv.decode_bcjr(llr.data_ptr(), y.data_ptr(), llr_a.data_ptr(), to_nodes.data_ptr(),
                      op_by_fromnode.data_ptr(), batch, to_nodes.shape[0], conv_n, num_syms,
                      algorithm, terminate, *raw(y))
    return llr


@_decode_bcjr.register_fake
def _(y, llr_a, to_nodes, op_by_fromnode, conv_n, algorithm, terminate):
    return y.new_empty(y.shape[0], y.shape[1] // conv_n)


def encode(bits: Tensor, to_nodes: Tensor, op_by_fromnode: Tensor, conv_n: int,
           num_term: int) -> Tensor:
    """`[batch, k]` bits (0.0 or 1.0) to the `[batch, (k + num_term) conv_n]`
    codeword bits, with `num_term` terminating steps."""
    if bits.dim() != 2:
        raise ValueError("bits must be [batch, k]")
    return _encode(bits, *_tables(to_nodes, op_by_fromnode), conv_n, num_term)


def decode_viterbi(y: Tensor, to_nodes: Tensor, op_by_fromnode: Tensor, conv_n: int,
                   hard: bool, terminate: bool) -> Tensor:
    """`[batch, n]` logits (or bits, with `hard`) to the `[batch, n / conv_n]`
    inputs of the most likely path, termination included."""
    if y.dim() != 2 or y.shape[1] % conv_n != 0:
        raise ValueError(f"y must be [batch, n] with n a multiple of {conv_n}")
    return _decode_viterbi(y, *_tables(to_nodes, op_by_fromnode), conv_n, hard, terminate)


def decode_bcjr(y: Tensor, llr_a: Tensor, to_nodes: Tensor, op_by_fromnode: Tensor,
                conv_n: int, algorithm: str, terminate: bool) -> Tensor:
    """`[batch, n]` channel logits and `[batch, n / conv_n]` a priori logits to
    the `[batch, n / conv_n]` a posteriori logits of the trellis inputs."""
    if y.dim() != 2 or y.shape[1] % conv_n != 0:
        raise ValueError(f"y must be [batch, n] with n a multiple of {conv_n}")
    if llr_a.shape != (y.shape[0], y.shape[1] // conv_n) or llr_a.dtype != y.dtype:
        raise ValueError("llr_a must be [batch, n / conv_n] in y's dtype")
    if algorithm not in ("map", "log", "maxlog"):
        raise ValueError("algorithm must be map, log or maxlog")
    return _decode_bcjr(y, llr_a, *_tables(to_nodes, op_by_fromnode), conv_n, algorithm,
                        terminate)

"""Convolutional codes as PyTorch custom operations: `sionna_rs::conv_encode`,
`sionna_rs::conv_decode_viterbi` and `sionna_rs::conv_decode_bcjr`.

Registered with `torch.library.custom_op`, so they work with `torch.compile`.
They have no gradients: the decoders call them only when none is needed, and
decode in PyTorch otherwise. PyTorch allocates every output and GPU work
buffer; the engine (`_native.phy.fec.conv`) only writes into them.

Every operation takes the trellis tables (`sionna_rs.phy.fec.conv.utils.Trellis`)
as `[ns, 2]` `torch.int32` tensors, and runs on CPU in single or double
precision or on GPU (CUDA build) in single precision with the batch padded to a
multiple of `CUDA_BLOCK` rows.
"""

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops import launch
from sionna_rs._ops.launch import aligned, padded, raw

_conv = _native.phy.fec.conv


def runs(x: Tensor) -> bool:
    """Whether the engine takes `x`: `[batch, length]` on CPU (f32/f64) or on
    GPU in a CUDA build (f32)."""
    if x.dim() != 2:
        return False
    if x.device.type == "cpu":
        return x.dtype in (torch.float32, torch.float64)
    return x.device.type == "cuda" and _native.HAS_CUDA and x.dtype == torch.float32


def _check_table(table: Tensor, shape: tuple[int, int] | None = None) -> None:
    if table.dtype != torch.int32 or table.dim() != 2 or table.shape[1] != 2:
        raise ValueError("trellis tables must be [ns, 2] int32 tensors")
    if shape is not None and table.shape != shape:
        raise ValueError("all trellis tables must have the same [ns, 2] shape")


def _tables(x: Tensor, to_nodes: Tensor, op_by_fromnode: Tensor) -> tuple[Tensor, Tensor]:
    _check_table(to_nodes)
    _check_table(op_by_fromnode, tuple(to_nodes.shape))
    dev = x.device
    return aligned(to_nodes.to(dev)), aligned(op_by_fromnode.to(dev))


def _extra_tables(x: Tensor, ns: int, from_nodes: Tensor | None, op_by_tonode: Tensor | None,
                  ip_by_tonode: Tensor | None) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    if from_nodes is None and op_by_tonode is None and ip_by_tonode is None:
        return None, None, None
    if from_nodes is None or op_by_tonode is None or ip_by_tonode is None:
        raise ValueError("from_nodes, op_by_tonode and ip_by_tonode must all be given together")
    for t in (from_nodes, op_by_tonode, ip_by_tonode):
        _check_table(t, (ns, 2))
    dev = x.device
    return aligned(from_nodes.to(dev)), aligned(op_by_tonode.to(dev)), aligned(ip_by_tonode.to(dev))


@torch.library.custom_op("sionna_rs::conv_encode", mutates_args=())
def _encode(bits: Tensor, to_nodes: Tensor, op_by_fromnode: Tensor, conv_n: int,
            num_term: int) -> Tensor:
    batch, k = bits.shape
    num_syms = k + num_term
    if batch == 0 or num_syms == 0:
        return bits.new_empty(batch, num_syms * conv_n)
    bits = padded(aligned(bits))
    padded_batch = bits.shape[0]
    cw = bits.new_empty(padded_batch, num_syms * conv_n)
    _conv.encode(cw.data_ptr(), bits.data_ptr(), to_nodes.data_ptr(), op_by_fromnode.data_ptr(),
                 padded_batch, to_nodes.shape[0], conv_n, num_syms, num_term, *raw(bits))
    return cw[:batch]


@_encode.register_fake
def _(bits, to_nodes, op_by_fromnode, conv_n, num_term):
    return bits.new_empty(bits.shape[0], (bits.shape[1] + num_term) * conv_n)


@torch.library.custom_op("sionna_rs::conv_decode_viterbi", mutates_args=())
def _decode_viterbi(y: Tensor, to_nodes: Tensor, op_by_fromnode: Tensor,
                    from_nodes: Tensor | None, op_by_tonode: Tensor | None,
                    ip_by_tonode: Tensor | None, conv_n: int, hard: bool,
                    terminate: bool) -> Tensor:
    batch, n = y.shape
    num_syms = n // conv_n
    if batch == 0 or num_syms == 0:
        return y.new_empty(batch, num_syms)
    rows = launch.block_rows(y)
    y = padded(aligned(y))
    padded_batch = y.shape[0]
    ns = to_nodes.shape[0]
    u_hat = y.new_empty(padded_batch, num_syms)
    if rows > 1:
        assert from_nodes is not None and op_by_tonode is not None and ip_by_tonode is not None
        work_f = y.new_empty((2 * ns + (1 << conv_n)) * padded_batch)
        survivor = y.new_empty(num_syms * ns * padded_batch, dtype=torch.uint8)
        fn_ptr, ot_ptr, it_ptr = (from_nodes.data_ptr(), op_by_tonode.data_ptr(),
                                  ip_by_tonode.data_ptr())
        wf_ptr, sv_ptr = work_f.data_ptr(), survivor.data_ptr()
    else:
        fn_ptr = ot_ptr = it_ptr = wf_ptr = sv_ptr = 0
    _conv.decode_viterbi(u_hat.data_ptr(), y.data_ptr(), to_nodes.data_ptr(),
                         op_by_fromnode.data_ptr(), fn_ptr, ot_ptr, it_ptr, wf_ptr, sv_ptr,
                         padded_batch, ns, conv_n, num_syms, hard, terminate, *raw(y))
    return u_hat[:batch]


@_decode_viterbi.register_fake
def _(y, to_nodes, op_by_fromnode, from_nodes, op_by_tonode, ip_by_tonode, conv_n, hard,
      terminate):
    return y.new_empty(y.shape[0], y.shape[1] // conv_n)


@torch.library.custom_op("sionna_rs::conv_decode_bcjr", mutates_args=())
def _decode_bcjr(y: Tensor, llr_a: Tensor, to_nodes: Tensor, op_by_fromnode: Tensor,
                 from_nodes: Tensor | None, op_by_tonode: Tensor | None,
                 ip_by_tonode: Tensor | None, conv_n: int, algorithm: str,
                 terminate: bool) -> Tensor:
    batch, n = y.shape
    num_syms = n // conv_n
    if batch == 0 or num_syms == 0:
        return y.new_empty(batch, num_syms)
    rows = launch.block_rows(y)
    y, llr_a = padded(aligned(y)), padded(aligned(llr_a))
    padded_batch = y.shape[0]
    ns = to_nodes.shape[0]
    llr = y.new_empty(padded_batch, num_syms)
    if rows > 1:
        assert from_nodes is not None and op_by_tonode is not None and ip_by_tonode is not None
        alpha = y.new_empty((num_syms + 1) * ns * padded_batch)
        work_f = y.new_empty((2 * ns + (1 << conv_n)) * padded_batch)
        fn_ptr, ot_ptr, it_ptr = (from_nodes.data_ptr(), op_by_tonode.data_ptr(),
                                  ip_by_tonode.data_ptr())
        al_ptr, wf_ptr = alpha.data_ptr(), work_f.data_ptr()
    else:
        fn_ptr = ot_ptr = it_ptr = al_ptr = wf_ptr = 0
    _conv.decode_bcjr(llr.data_ptr(), y.data_ptr(), llr_a.data_ptr(), to_nodes.data_ptr(),
                      op_by_fromnode.data_ptr(), fn_ptr, ot_ptr, it_ptr, al_ptr, wf_ptr,
                      padded_batch, ns, conv_n, num_syms, algorithm, terminate, *raw(y))
    return llr[:batch]


@_decode_bcjr.register_fake
def _(y, llr_a, to_nodes, op_by_fromnode, from_nodes, op_by_tonode, ip_by_tonode, conv_n,
      algorithm, terminate):
    return y.new_empty(y.shape[0], y.shape[1] // conv_n)


def encode(bits: Tensor, to_nodes: Tensor, op_by_fromnode: Tensor, conv_n: int,
           num_term: int) -> Tensor:
    """`[batch, k]` bits (0.0 or 1.0) to the `[batch, (k + num_term) conv_n]`
    codeword bits, with `num_term` terminating steps."""
    if bits.dim() != 2:
        raise ValueError("bits must be [batch, k]")
    return _encode(bits, *_tables(bits, to_nodes, op_by_fromnode), conv_n, num_term)


def decode_viterbi(y: Tensor, to_nodes: Tensor, op_by_fromnode: Tensor, conv_n: int,
                   hard: bool, terminate: bool, from_nodes: Tensor | None = None,
                   op_by_tonode: Tensor | None = None,
                   ip_by_tonode: Tensor | None = None) -> Tensor:
    """`[batch, n]` logits (or bits, with `hard`) to the `[batch, n / conv_n]`
    inputs of the most likely path, termination included."""
    if y.dim() != 2 or y.shape[1] % conv_n != 0:
        raise ValueError(f"y must be [batch, n] with n a multiple of {conv_n}")
    to_t, op_t = _tables(y, to_nodes, op_by_fromnode)
    extra = _extra_tables(y, to_t.shape[0], from_nodes, op_by_tonode, ip_by_tonode)
    return _decode_viterbi(y, to_t, op_t, *extra, conv_n, hard, terminate)


def decode_bcjr(y: Tensor, llr_a: Tensor, to_nodes: Tensor, op_by_fromnode: Tensor,
                conv_n: int, algorithm: str, terminate: bool,
                from_nodes: Tensor | None = None, op_by_tonode: Tensor | None = None,
                ip_by_tonode: Tensor | None = None) -> Tensor:
    """`[batch, n]` channel logits and `[batch, n / conv_n]` a priori logits to
    the `[batch, n / conv_n]` a posteriori logits of the trellis inputs."""
    if y.dim() != 2 or y.shape[1] % conv_n != 0:
        raise ValueError(f"y must be [batch, n] with n a multiple of {conv_n}")
    if llr_a.shape != (y.shape[0], y.shape[1] // conv_n) or llr_a.dtype != y.dtype:
        raise ValueError("llr_a must be [batch, n / conv_n] in y's dtype")
    if algorithm not in ("map", "log", "maxlog"):
        raise ValueError("algorithm must be map, log or maxlog")
    to_t, op_t = _tables(y, to_nodes, op_by_fromnode)
    extra = _extra_tables(y, to_t.shape[0], from_nodes, op_by_tonode, ip_by_tonode)
    return _decode_bcjr(y, llr_a, to_t, op_t, *extra, conv_n, algorithm, terminate)

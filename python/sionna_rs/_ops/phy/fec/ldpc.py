"""Flooding belief-propagation decoding as a PyTorch custom operation,
`sionna_rs::ldpc_decode`.

Registered with `torch.library.custom_op`, so it works with `torch.compile`.
It has no gradient: the decoders call it only when none is needed, and decode
in PyTorch otherwise. PyTorch allocates every output; the engine
(`_native.phy.fec.ldpc`) only writes into it.
"""

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import raw

_ldpc = _native.phy.fec.ldpc


@torch.library.custom_op("sionna_rs::ldpc_decode", mutates_args=())
def _decode(llr: Tensor, state: Tensor | None, cn_of_edge: Tensor, vn_of_edge: Tensor,
            num_cns: int, cn_update: str, num_iter: int,
            llr_max: float | None) -> tuple[Tensor, Tensor]:
    batch, num_vns = llr.shape
    num_edges = cn_of_edge.shape[0]
    llr, cn, vn = llr.contiguous(), cn_of_edge.contiguous(), vn_of_edge.contiguous()
    state = None if state is None else state.contiguous()
    x_hat, state_out = torch.empty_like(llr), llr.new_empty(batch, num_edges)
    _ldpc.decode(x_hat.data_ptr(), state_out.data_ptr(), llr.data_ptr(),
                 0 if state is None else state.data_ptr(), cn.data_ptr(), vn.data_ptr(),
                 batch, num_cns, num_vns, num_edges, cn_update, num_iter, llr_max, *raw(llr))
    return x_hat, state_out


@_decode.register_fake
def _(llr, state, cn_of_edge, vn_of_edge, num_cns, cn_update, num_iter, llr_max):
    return torch.empty_like(llr), llr.new_empty(llr.shape[0], cn_of_edge.shape[0])


def runs(llr: Tensor, state: Tensor | None) -> bool:
    """Whether the engine decodes these inputs: on CPU, in single or double
    precision (there is no GPU kernel yet)."""
    return (llr.device.type == "cpu" and llr.dtype in (torch.float32, torch.float64)
            and (state is None or state.dtype == llr.dtype))


def decode(llr: Tensor, state: Tensor | None, cn_of_edge: Tensor, vn_of_edge: Tensor,
           num_cns: int, cn_update: str, num_iter: int,
           llr_max: float | None) -> tuple[Tensor, Tensor]:
    """`[batch, n]` logits to `([batch, n]` logits, `[batch, num_edges]` v2c
    messages)`, starting from `state` if given. The edges `(cn_of_edge[e],
    vn_of_edge[e])`, `torch.int64`, give the state's order."""
    if llr.dim() != 2 or (state is not None and state.shape != (llr.shape[0], len(cn_of_edge))):
        raise ValueError("llr must be [batch, n] and state [batch, num_edges]")
    return _decode(llr, state, cn_of_edge.long(), vn_of_edge.long(), num_cns, cn_update,
                   num_iter, llr_max)

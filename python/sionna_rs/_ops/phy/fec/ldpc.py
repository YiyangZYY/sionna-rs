"""Flooding belief-propagation decoding as a PyTorch custom operation,
`sionna_rs::ldpc_decode`.

Registered with `torch.library.custom_op`, so it works with `torch.compile`.
It has no gradient: the decoders call it only when none is needed, and decode
in PyTorch otherwise. PyTorch allocates every output and the GPU work buffer;
the engine (`_native.phy.fec.ldpc`) only writes into them.

The graph arrives as the two edge tables the engine takes, `[num_nodes, width]`
`torch.int32` padded with -1: each check node's and each variable node's edges.
`tables` builds them from the edges, once per decoder.

On a GPU the kernels work in blocks of `CUDA_BLOCK` codewords and read whole
rows, so every tensor is padded: the batch to a multiple of the block, the rows
to a multiple of 16, and the tables to a power-of-two width.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops import launch
from sionna_rs._ops.launch import aligned, padded, raw

_ldpc = _native.phy.fec.ldpc

# The widest node degree the GPU kernels take (a tile dimension).
MAX_DEGREE = 64


def tables(cn_of_edge: Tensor, vn_of_edge: Tensor, num_cns: int,
           num_vns: int) -> tuple[Tensor, Tensor]:
    """The edge tables of the graph `(cn_of_edge[e], vn_of_edge[e])`: each
    node's edges in increasing order, `[num_nodes, width]` `int32`, padded
    with -1."""
    from sionna_rs.phy.fec.ldpc.sparse_rows import padded_rows

    out = []
    edges = torch.arange(len(cn_of_edge))
    for node, count in ((cn_of_edge, num_cns), (vn_of_edge, num_vns)):
        table = padded_rows(node.cpu(), edges, count, len(edges))
        # `padded_rows` pads with the edge count; the engine wants -1.
        table = torch.where(table < len(edges), table, -1)
        out.append(table.to(torch.int32).to(node.device))
    return out[0], out[1]


def _width(table: Tensor, rows: int) -> int:
    """The width the tables are padded to: a power of two on a GPU, their own
    otherwise."""
    width = max(table.shape[1], 1)
    if rows == 1:
        return width
    return 1 << (width - 1).bit_length()


@torch.library.custom_op("sionna_rs::ldpc_decode", mutates_args=())
def _decode(llr: Tensor, state: Tensor | None, cn_edges: Tensor, vn_edges: Tensor,
            num_edges: int, cn_update: str, num_iter: int,
            llr_max: float | None) -> tuple[Tensor, Tensor]:
    batch, num_vns = llr.shape
    num_cns = cn_edges.shape[0]
    # Through the module, so that a test can stand in for it, as `padded` does.
    rows = launch.block_rows(llr)
    # The engine reads whole rows, so pad them too (16 floats, as the kernels'
    # alignment hints assume); on CPU `step` is 1 and nothing is padded.
    step = 16 if rows > 1 else 1
    vn_stride = -(-num_vns // step) * step
    edge_stride = -(-num_edges // step) * step
    cn_width, vn_width = _width(cn_edges, rows), _width(vn_edges, rows)

    llr = padded(aligned(F.pad(llr, (0, vn_stride - num_vns))))
    if state is not None:
        state = padded(aligned(F.pad(state, (0, edge_stride - num_edges))))
    cn = aligned(F.pad(cn_edges, (0, cn_width - cn_edges.shape[1]), value=-1))
    vn = aligned(F.pad(vn_edges, (0, vn_width - vn_edges.shape[1]), value=-1))

    padded_batch = llr.shape[0]
    x_hat = torch.empty_like(llr)
    state_out = llr.new_empty(padded_batch, edge_stride)
    # The kernels' messages and per-node LLRs; nothing on CPU.
    work = (llr.new_empty((2 * num_edges + num_vns) * padded_batch) if rows > 1
            else llr.new_empty(0))
    _ldpc.decode(x_hat.data_ptr(), state_out.data_ptr(), llr.data_ptr(),
                 0 if state is None else state.data_ptr(), cn.data_ptr(), vn.data_ptr(),
                 work.data_ptr() if rows > 1 else 0,
                 padded_batch, num_cns, num_vns, num_edges, cn_width, vn_width,
                 vn_stride, edge_stride, cn_update, num_iter, llr_max, *raw(llr))
    return x_hat[:batch, :num_vns].contiguous(), state_out[:batch, :num_edges].contiguous()


@_decode.register_fake
def _(llr, state, cn_edges, vn_edges, num_edges, cn_update, num_iter, llr_max):
    return torch.empty_like(llr), llr.new_empty(llr.shape[0], num_edges)


def runs(llr: Tensor, state: Tensor | None, max_degree: int) -> bool:
    """Whether the engine decodes these inputs: on CPU in single or double
    precision; on a GPU only in a build with the kernels, in single precision,
    and for node degrees the kernels' tiles hold."""
    if state is not None and state.dtype != llr.dtype:
        return False
    if llr.device.type == "cpu":
        return llr.dtype in (torch.float32, torch.float64)
    return (llr.device.type == "cuda" and _native.HAS_CUDA
            and llr.dtype == torch.float32 and max_degree <= MAX_DEGREE)


def decode(llr: Tensor, state: Tensor | None, cn_edges: Tensor, vn_edges: Tensor,
           num_edges: int, cn_update: str, num_iter: int,
           llr_max: float | None) -> tuple[Tensor, Tensor]:
    """`[batch, n]` logits to `([batch, n]` logits, `[batch, num_edges]` v2c
    messages)`, starting from `state` if given. The edge tables come from
    `tables`, and number the state's edges."""
    if llr.dim() != 2 or (state is not None and state.shape != (llr.shape[0], num_edges)):
        raise ValueError("llr must be [batch, n] and state [batch, num_edges]")
    return _decode(llr, state, cn_edges, vn_edges, num_edges, cn_update, num_iter, llr_max)

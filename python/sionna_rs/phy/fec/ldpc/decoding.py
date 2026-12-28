"""Belief-propagation decoding of LDPC codes, and of 5G NR LDPC codes with rate
recovery.

Follows `LDPCBPDecoder` and `LDPC5GDecoder` in Sionna 2.2.1's
`sionna/phy/fec/ldpc/decoding.py`.

Two paths decode the same way:
- the Rust engine (`sionna_rs._ops.phy.fec.ldpc`): flooding schedule, one of
  the four check-node rules, the "sum" variable-node update, no callbacks,
  without gradients; the maths is in `src/phy/fec/ldpc/decode.rs`. On CPU it
  computes in double precision whatever the input's; on a GPU its kernels run
  in single precision, for node degrees up to 64;
- plain PyTorch, Sionna's formulation, differentiable by autograd: for
  everything else (gradients, callbacks, custom rules and schedules, double
  precision on a GPU, and codes whose nodes the kernels' tiles cannot hold).

Messages live on the edges of the Tanner graph, one per one in the parity-check
matrix, as `[batch, num_edges]`. The edges are numbered by variable node, then
by check node; the decoder's state (`return_state`) uses that order. To update
the nodes, the messages are gathered into a padded view per node,
`[batch, num_nodes, max_degree]`, and gathered back.

Inputs and outputs are logits, ln(Pr(1) / Pr(0)), as everywhere in sionna-rs;
inside, the messages are LLRs ln(Pr(0) / Pr(1)), as in the literature.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sionna_rs._ops.phy.fec import ldpc as engine
from sionna_rs.phy.fec.ldpc.encoding import LDPC5GEncoder
from sionna_rs.phy.fec.ldpc.node_updates import (CN_UPDATES, VN_UPDATES, cn_update_minsum,
                                                 cn_update_offset_minsum, cn_update_phi,
                                                 cn_update_tanh, vn_update_sum)

# The check-node rules the engine has, by Sionna name.
ENGINE_RULES = {cn_update_phi: "boxplus-phi", cn_update_tanh: "boxplus",
                cn_update_minsum: "minsum", cn_update_offset_minsum: "offset-minsum"}
from sionna_rs.phy.fec.ldpc.sparse_rows import padded_rows


def edges(pcm) -> tuple[Tensor, Tensor, int, int]:
    """`(cn, vn, num_cns, num_vns)`: the check and variable node of every one
    in `pcm` (a dense or sparse tensor, an array, or a SciPy sparse matrix),
    ordered by variable node, then check node."""
    if hasattr(pcm, "tocoo"):  # SciPy
        coo = pcm.tocoo()
        cn, vn, values = (torch.as_tensor(a) for a in (coo.row, coo.col, coo.data))
    else:
        pcm = torch.as_tensor(pcm)
        if pcm.is_sparse:
            pcm = pcm.coalesce()
            (cn, vn), values = pcm.indices(), pcm.values()
        else:
            cn, vn = torch.nonzero(pcm, as_tuple=True)
            values = pcm[cn, vn]
    if not (values == 1).all():
        raise ValueError("the parity-check matrix must contain only zeros and ones")
    order = torch.argsort(cn.long(), stable=True)
    order = order[torch.argsort(vn.long()[order], stable=True)]
    return cn.long()[order], vn.long()[order], pcm.shape[0], pcm.shape[1]


class LDPCBPDecoder(nn.Module):
    """Belief-propagation decoder for any LDPC code.

    :param pcm: the parity-check matrix, `[n - k, n]`, zeros and ones.
    :param cn_update: "boxplus-phi" (default), "boxplus", "minsum",
        "offset-minsum", "identity", or a function with the signature of
        those in `node_updates`.
    :param vn_update: "sum" (default), "identity", or a function.
    :param cn_schedule: "flooding" (every check node at once), or
        `[num_steps, num_nodes]` check-node indices to update in turn in each
        iteration.
    :param hard_out: return hard-decided bits instead of logits.
    :param num_iter: iterations, fixed (no early stopping).
    :param llr_max: clip the input and every message to +-llr_max; None for no
        clipping.
    :param v2c_callbacks: functions `f(msg, it, x_hat) -> msg` applied to the
        variable nodes' outgoing messages after each update (`msg`:
        `[batch, num_vns, max_degree]`), e.g. to weight them.
    :param c2v_callbacks: functions `f(msg, it) -> msg` applied to the check
        nodes' outgoing messages.
    :param return_state: also return the messages from the variable nodes
        (`[batch, num_edges]`, logits), and accept them back as `msg_v2c`, for
        iterative detection and decoding.

    Input: `llr_ch`, `[..., n]` logits; optionally `num_iter` and `msg_v2c`.
    Output: `[..., n]` logits or bits (and the state with `return_state`).
    """

    def __init__(self, pcm, cn_update: str | Callable = "boxplus-phi",
                 vn_update: str | Callable = "sum", cn_schedule: str | Tensor = "flooding",
                 hard_out: bool = True, num_iter: int = 20, llr_max: float | None = 20.0,
                 v2c_callbacks: list[Callable] | None = None,
                 c2v_callbacks: list[Callable] | None = None, return_state: bool = False,
                 device: torch.device | str | None = None):
        super().__init__()
        if num_iter < 0:
            raise ValueError(f"num_iter cannot be negative, got {num_iter}")
        self.cn_update = cn_update if callable(cn_update) else CN_UPDATES[cn_update]
        self.vn_update = vn_update if callable(vn_update) else VN_UPDATES[vn_update]
        self.hard_out, self.num_iter, self.return_state = hard_out, num_iter, return_state
        self.llr_max = None if llr_max is None else float(llr_max)
        self.v2c_callbacks = list(v2c_callbacks or [])
        self.c2v_callbacks = list(c2v_callbacks or [])

        cn, vn, self.num_cns, self.num_vns = edges(pcm)
        self.num_edges = len(cn)
        self.register_buffer("cn_of_edge", cn.to(device))
        self.register_buffer("vn_of_edge", vn.to(device))
        # Each node's edges as padded rows; padding points at an extra edge
        # whose message is always 0.
        ids = torch.arange(self.num_edges)
        for name, node, count in (("cn", cn, self.num_cns), ("vn", vn, self.num_vns)):
            index = padded_rows(node, ids, count, self.num_edges)
            valid = index < self.num_edges
            position = torch.empty(self.num_edges, dtype=torch.int64)
            position[index[valid]] = torch.nonzero(valid.flatten()).flatten()
            self.register_buffer(f"{name}_index", index.to(device))
            self.register_buffer(f"{name}_mask", valid.float().to(device))
            self.register_buffer(f"{name}_position", position.to(device))

        # The engine's own view of the graph: each node's edges, padded with -1.
        cn_table, vn_table = engine.tables(cn, vn, self.num_cns, self.num_vns)
        self.register_buffer("cn_table", cn_table.to(device))
        self.register_buffer("vn_table", vn_table.to(device))
        self.max_degree = max(cn_table.shape[1], vn_table.shape[1])

        if isinstance(cn_schedule, str):
            if cn_schedule != "flooding":
                raise ValueError(f"cn_schedule must be 'flooding' or an array, got {cn_schedule!r}")
            self.schedule = None
        else:
            schedule = torch.as_tensor(cn_schedule).long()
            if schedule.dim() != 2 or schedule.min() < 0 or schedule.max() >= self.num_cns:
                raise ValueError("cn_schedule must be [steps, nodes] check-node indices")
            self.register_buffer("schedule", schedule.to(device))

    def _gather(self, msg: Tensor, node: str) -> Tensor:
        """`[batch, num_edges]` messages as `[batch, num_nodes, max_degree]`."""
        return F.pad(msg, (0, 1))[:, getattr(self, f"{node}_index")]

    def _scatter(self, msg: Tensor, node: str) -> Tensor:
        """The inverse of `_gather`."""
        return msg.flatten(1)[:, getattr(self, f"{node}_position")]

    def _cn_step(self, msg_v2c: Tensor, msg_c2v: Tensor, it: int, cns: Tensor | None) -> Tensor:
        """Updates the check nodes `cns` (all if None); returns the messages to
        the variable nodes."""
        if cns is None:
            index, mask = self.cn_index, self.cn_mask
        else:
            index, mask = self.cn_index[cns], self.cn_mask[cns]
        msg = self.cn_update(F.pad(msg_v2c, (0, 1))[:, index], mask, self.llr_max)
        for callback in self.c2v_callbacks:
            msg = callback(msg, it)
        if cns is None:
            return self._scatter(msg, "cn")
        # Write only these nodes' edges; padding lands on the extra edge.
        updated = F.pad(msg_c2v, (0, 1)).index_copy(1, index.flatten(), msg.flatten(1))
        return updated[:, :-1]

    def _engine_runs(self, llr_ch: Tensor, msg_v2c: Tensor | None) -> bool:
        """Whether the Rust engine can decode this call (see the module header)."""
        if (self.cn_update not in ENGINE_RULES or self.vn_update is not vn_update_sum
                or self.v2c_callbacks or self.c2v_callbacks or self.schedule is not None):
            return False
        needs_grad = torch.is_grad_enabled() and (
            llr_ch.requires_grad or (msg_v2c is not None and msg_v2c.requires_grad))
        return not needs_grad and engine.runs(llr_ch, msg_v2c, self.max_degree)

    def decode(self, llr_ch: Tensor, num_iter: int | None = None,
               msg_v2c: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Decodes `[batch, n]` logits; returns the output and the state."""
        num_iter = self.num_iter if num_iter is None else num_iter
        if self._engine_runs(llr_ch, msg_v2c):
            x, state = engine.decode(llr_ch, msg_v2c, self.cn_table, self.vn_table,
                                     self.num_edges, ENGINE_RULES[self.cn_update], num_iter,
                                     self.llr_max)
            # A bit is 1 where its LLR is <= 0, i.e. where its logit is >= 0.
            return ((x >= 0).to(x.dtype) if self.hard_out else x), state
        if self.llr_max is not None:
            llr_ch = llr_ch.clamp(-self.llr_max, self.llr_max)
        llr = -llr_ch  # logits to LLRs
        msg_v2c = llr[:, self.vn_of_edge] if msg_v2c is None else -msg_v2c
        msg_c2v = torch.zeros_like(msg_v2c)
        if self.v2c_callbacks:
            msg = self._gather(msg_v2c, "vn")
            for callback in self.v2c_callbacks:
                msg = callback(msg, 0, llr)
            msg_v2c = self._scatter(msg, "vn")

        x_hat = llr
        steps = [None] if self.schedule is None else list(self.schedule)
        for it in range(num_iter):
            for cns in steps:
                msg_c2v = self._cn_step(msg_v2c, msg_c2v, it, cns)
                msg, x_hat = self.vn_update(self._gather(msg_c2v, "vn"), self.vn_mask, llr,
                                            self.llr_max)
                for callback in self.v2c_callbacks:
                    msg = callback(msg, it + 1, x_hat)
                msg_v2c = self._scatter(msg, "vn")

        out = (x_hat <= 0).to(llr.dtype) if self.hard_out else -x_hat
        return out, -msg_v2c

    def forward(self, llr_ch: Tensor, num_iter: int | None = None,
                msg_v2c: Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
        if llr_ch.shape[-1] != self.num_vns:
            raise ValueError(f"the last dimension must be n={self.num_vns}")
        out, state = self.decode(llr_ch.reshape(-1, self.num_vns), num_iter, msg_v2c)
        out = out.reshape(llr_ch.shape)
        return (out, state) if self.return_state else out


class LDPC5GDecoder(LDPCBPDecoder):
    """Belief-propagation decoder for the 5G NR LDPC code of an encoder,
    undoing its rate matching.

    :param encoder: the `LDPC5GEncoder` whose codewords are decoded.
    :param return_infobits: return the k information bits; otherwise the n
        codeword bits.
    :param prune_pcm: drop the parity checks of parity bits that were never
        sent, for speed. Those bits carry no information, so the result
        changes only by rounding (in single precision, the check-node rules'
        clamping lets them pass tiny messages).
    :param cn_schedule: as for `LDPCBPDecoder`, or "layered": the check nodes
        in blocks of Z, one block after another.
    :param harq_mode: the input holds several redundancy versions of each
        codeword, `[..., len(rv), n]`, whose LLRs are added up. With this
        disabled, only RV 0 is supported (`rv=None` or `rv=[0]`), and all
        dimensions preceding `n` are batch dimensions.

    The other parameters are those of `LDPCBPDecoder`.

    Input: `llr_ch`, `[..., n]` logits (or `[..., len(rv), n]` with
    `harq_mode`); optionally `rv`, `num_iter` and `msg_v2c`.
    Output: `[..., k]` or `[..., n]` logits or bits.
    """

    FILLER_LLR = 1e4  # the fillers' known zero, when LLRs are not clipped

    def __init__(self, encoder: LDPC5GEncoder, cn_update: str | Callable = "boxplus-phi",
                 vn_update: str | Callable = "sum", cn_schedule: str | Tensor = "flooding",
                 hard_out: bool = True, return_infobits: bool = True, num_iter: int = 20,
                 llr_max: float | None = 20.0, v2c_callbacks: list[Callable] | None = None,
                 c2v_callbacks: list[Callable] | None = None, prune_pcm: bool = True,
                 return_state: bool = False, harq_mode: bool = False,
                 device: torch.device | str | None = None):
        if not isinstance(encoder, LDPC5GEncoder):
            raise TypeError("encoder must be an LDPC5GEncoder")
        layered = isinstance(cn_schedule, str) and cn_schedule == "layered"
        rows, cols = encoder.pcm_rows, encoder.pcm_cols
        n_ldpc, z = encoder.n_ldpc, encoder.z
        pruned = 0
        if prune_pcm and not harq_mode:
            # The last variable nodes have degree 1: each is a parity bit
            # checked by one row of its own. Those never sent tell the decoder
            # nothing, and go with their rows.
            degree = torch.bincount(cols, minlength=n_ldpc)
            last = n_ldpc
            while last > 1 and degree[last - 1] == 1:
                last -= 1
            unsent = encoder.n_cb_comp - encoder.n
            if layered:
                unsent = unsent // z * z
            pruned = n_ldpc - max(last, n_ldpc - unsent)
        num_cns = n_ldpc - encoder.k_ldpc - pruned
        keep = (rows < num_cns) & (cols < n_ldpc - pruned)
        pcm = torch.sparse_coo_tensor(torch.stack([rows[keep], cols[keep]]),
                                      torch.ones(int(keep.sum())),
                                      (num_cns, n_ldpc - pruned), check_invariants=True)
        if layered:
            cn_schedule = torch.arange(num_cns).reshape(num_cns // z, z)
        super().__init__(pcm, cn_update, vn_update, cn_schedule, hard_out, num_iter, llr_max,
                         v2c_callbacks, c2v_callbacks, return_state, device)
        self.encoder = encoder
        self.return_infobits, self.harq_mode = return_infobits, harq_mode
        self.num_pruned = pruned

    def _buffer(self, llr_ch: Tensor, rv: list[int] | None) -> tuple[Tensor, list[int]]:
        """The circular buffer's LLRs, `[batch, buffer length]`, zero where
        nothing was received, and the leading shape of the input."""
        enc, n = self.encoder, self.encoder.n
        length = enc.n_cb_comp - self.num_pruned
        shape = list(llr_ch.shape)
        if not self.harq_mode:
            if rv is not None and list(rv) != [0]:
                raise ValueError("only rv=[0] is supported without harq_mode=True")
            llr = llr_ch.reshape(-1, n)
            if enc.num_bits_per_symbol is not None:
                llr = llr[:, enc.out_int_inv]
            return F.pad(llr, (0, length - n)), shape[:-1]

        rv = [0] if rv is None else list(rv)
        starts = enc.get_start_positions_comp(rv)
        if len(rv) > 1:
            if len(shape) < 2 or shape[-2] != len(rv):
                raise ValueError(f"expected [..., len(rv), n] with len(rv)={len(rv)}, got {shape}")
            leading = shape[:-2]
        else:
            leading = shape[:-2] if len(shape) >= 3 and shape[-2] == 1 else shape[:-1]
        versions = llr_ch.reshape(-1, len(rv), n)
        buffer = llr_ch.new_zeros(versions.shape[0], length)
        for i, start in enumerate(starts):
            llr = versions[:, i]
            if enc.num_bits_per_symbol is not None:
                llr = llr[:, enc.out_int_inv]
            buffer = buffer + F.pad(llr, (0, length - n)).roll(start, dims=1)
        return buffer, leading

    def forward(self, llr_ch: Tensor, rv: list[int] | None = None, num_iter: int | None = None,
                msg_v2c: Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
        enc, k, z = self.encoder, self.encoder.k, self.encoder.z
        if llr_ch.shape[-1] != enc.n:
            raise ValueError(f"the last dimension must be n={enc.n}")
        buffer, leading = self._buffer(llr_ch, rv)
        batch = buffer.shape[0]

        # The mother codeword: the first 2Z bits were never sent (LLR 0), and
        # the fillers are known zeros.
        filler = self.FILLER_LLR if self.llr_max is None else self.llr_max
        systematic = k - 2 * z
        llr = torch.cat([buffer.new_zeros(batch, 2 * z), buffer[:, :systematic],
                         buffer.new_full((batch, enc.k_filler), -filler),
                         buffer[:, systematic:]], dim=1)
        x, state = self.decode(llr, num_iter, msg_v2c)

        if self.return_infobits:
            out = x[:, :k].reshape(leading + [k])
        else:
            x = torch.cat([x[:, :k], x[:, enc.k_ldpc:]], dim=1)[:, 2 * z:2 * z + enc.n]
            if enc.num_bits_per_symbol is not None:
                x = x[:, enc.out_int]
            out = x.reshape(leading + [enc.n])
        return (out, state) if self.return_state else out

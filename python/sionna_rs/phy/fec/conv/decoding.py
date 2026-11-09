"""Viterbi and BCJR decoding of rate-1/n convolutional codes.

Follows `ViterbiDecoder` and `BCJRDecoder` in Sionna 2.2.1's
`sionna/phy/fec/conv/decoding.py` (kind b). Two paths:
- the Rust engine (`sionna_rs._ops.phy.fec.conv`), on CPU in single or double
  precision, whenever no gradient is needed;
- the reference versions, in PyTorch: plain recursions over the trellis, one
  symbol at a time, across the batch at once.

LLRs follow the project's convention, `log(p(b = 1) / p(b = 0))`, so a
positive LLR means a 1.

- Viterbi (Viterbi, 1967): the maximum-likelihood path. Each transition costs
  the sum over its output bits of `+llr` where it emits a 0 and `-llr` where
  it emits a 1 (`"soft_llr"`), or the Hamming distance to hard input bits
  (`"hard"`). The survivor of each state is kept, then traced back from the
  zero state (terminated code) or the best state.
- BCJR (Bahl, Cocke, Jelinek, Raviv, 1974): the a-posteriori LLR of each
  information bit, from forward (alpha) and backward (beta) recursions over
  the branch metrics gamma. `"map"` works with probabilities, normalised each
  step; `"log"` with their logs and log-sum-exp; `"maxlog"` replaces
  log-sum-exp by the maximum.

Ties go to the first candidate, as `argmin` / `argmax` pick it, matching Sionna.
"""

import math

import torch
from torch import Tensor, nn

from sionna_rs._ops.phy.fec import conv as engine
from sionna_rs.phy.fec.conv.utils import Trellis, resolve_gen_poly

__all__ = ["ViterbiDecoder", "BCJRDecoder"]


class _TrellisDecoder(nn.Module):
    """The trellis, its sizes, and the symbol bits of every output symbol."""

    def __init__(self, encoder, gen_poly, rate, constraint_length, rsc, terminate, dtype, device):
        super().__init__()
        if encoder is not None:
            self.gen_poly, self.terminate = encoder.gen_poly, encoder.terminate
            self.trellis = encoder.trellis
        else:
            self.gen_poly = resolve_gen_poly(gen_poly, rate, constraint_length)
            self.terminate = terminate
            self.trellis = Trellis(self.gen_poly, rsc=rsc, device=device)
        self._dtype = dtype
        self._n = None

    @property
    def mu(self) -> int:
        return self.trellis.mu

    @property
    def n(self) -> int | None:
        return self._n

    @property
    def k(self) -> int | None:
        """Information bits per codeword, known after the first call."""
        if self._n is None:
            return None
        return self._n // self.trellis.conv_n - (self.mu if self.terminate else 0)

    @property
    def coderate(self) -> float:
        if self.terminate and self._n is not None:
            return self.k / self._n
        return 1.0 / self.trellis.conv_n

    def _setup(self, x: Tensor) -> Tensor:
        """Check the length, move the trellis, and reshape to `[batch, symbols, conv_n]`."""
        n = x.shape[-1]
        if n % self.trellis.conv_n != 0:
            raise ValueError("Length of codeword should be divisible by number of output bits "
                             "per symbol.")
        self._n = n
        if self.trellis.device != x.device:
            self.trellis.to(x.device)
        return x.reshape(math.prod(x.shape[:-1]), n // self.trellis.conv_n, self.trellis.conv_n)

    def _symbol_signs(self, device) -> Tensor:
        """`1 - 2 b` for each bit `b` of each output symbol, `[2^conv_n, conv_n]`."""
        conv_n = self.trellis.conv_n
        symbols = torch.arange(2**conv_n, device=device).unsqueeze(-1)
        bits = (symbols >> torch.arange(conv_n - 1, -1, -1, device=device)) & 1
        return (1 - 2 * bits).to(self._dtype)


class ViterbiDecoder(_TrellisDecoder):
    """Maximum-likelihood sequence decoding.

    :param encoder: a `ConvEncoder` to take the code from; or give the code
        with `gen_poly` / `rate` / `constraint_length`, `rsc` and `terminate`.
    :param method: `"soft_llr"` for LLR input, `"hard"` for bit input.
    :param return_info_bits: return the `k` information bits rather than the
        `n` codeword bits of the decoded path.
    """

    def __init__(self, *, encoder=None, gen_poly=None, rate: float = 1 / 2,
                 constraint_length: int = 3, rsc: bool = False, terminate: bool = False,
                 method: str = "soft_llr", return_info_bits: bool = True,
                 dtype: torch.dtype = torch.float32, device: torch.device | str | None = None):
        super().__init__(encoder, gen_poly, rate, constraint_length, rsc, terminate, dtype, device)
        if method not in ("soft_llr", "hard"):
            raise ValueError("method must be 'soft_llr' or 'hard'.")
        self.method = method
        self.return_info_bits = return_info_bits

    def _branch_metrics(self, y: Tensor) -> Tensor:
        """The cost of each output symbol at each step, `[batch, symbols, 2^conv_n]`."""
        signs = self._symbol_signs(y.device)
        if self.method == "soft_llr":
            return y.to(self._dtype) @ signs.T
        bits = (1 - signs) / 2
        return (torch.remainder(y.to(self._dtype), 2).unsqueeze(2) - bits).abs().sum(dim=-1)

    def forward(self, inputs: Tensor) -> Tensor:
        y = self._setup(inputs)
        tr = self.trellis
        batch, num_syms = y.shape[:2]
        x = y.reshape(batch, num_syms * tr.conv_n).to(self._dtype)
        if engine.runs(x):  # hard decisions: no gradient to keep
            u = engine.decode_viterbi(x.detach(), tr.to_nodes, tr.op_by_fromnode, tr.conv_n,
                                      self.method == "hard", self.terminate,
                                      tr.from_nodes, tr.op_by_tonode, tr.ip_by_tonode)
            if self.return_info_bits:
                out = u[:, :self.k]
            else:  # the codeword of the path, termination included
                out = engine.encode(u, tr.to_nodes, tr.op_by_fromnode, tr.conv_n, 0)
            return out.reshape(*inputs.shape[:-1], out.shape[-1])
        bm = self._branch_metrics(y)
        from_nodes, op_by_tonode = tr.from_nodes.long(), tr.op_by_tonode.long()

        # Forward pass: the best metric into each state, and where it came from.
        metric = torch.full((batch, tr.ns), 2.0**20, dtype=self._dtype, device=y.device)
        metric[:, 0] = 0.0
        survivors = []
        for t in range(num_syms):
            candidates = metric[:, from_nodes] + bm[:, t, op_by_tonode]  # [batch, ns, 2]
            metric, best = candidates.min(dim=-1)
            survivors.append(torch.gather(from_nodes.expand(batch, -1, -1), 2,
                                          best.unsqueeze(-1)).squeeze(-1))

        # Trace back from the zero state or the best one.
        state = (torch.zeros(batch, dtype=torch.long, device=y.device) if self.terminate
                 else metric.argmin(dim=-1))
        path = [state]
        for t in range(num_syms - 1, 0, -1):
            state = torch.gather(survivors[t], 1, state.unsqueeze(-1)).squeeze(-1)
            path.append(state)
        path.append(torch.zeros_like(state))
        path = torch.stack(path[::-1], dim=1)  # [batch, num_syms + 1], from the zero state

        prev, nxt = path[:, :-1], path[:, 1:]
        if self.return_info_bits:
            # The input bit is the one that takes prev to nxt.
            out = (tr.to_nodes.long()[prev, 1] == nxt).to(self._dtype)[:, :self.k]
        else:
            symbols = tr.op_mat.long()[prev, nxt]
            shifts = torch.arange(tr.conv_n - 1, -1, -1, device=y.device)
            out = (symbols.unsqueeze(-1) >> shifts) & 1
            out = out.reshape(batch, num_syms * tr.conv_n).to(self._dtype)
        return out.reshape(*inputs.shape[:-1], out.shape[-1])


class BCJRDecoder(_TrellisDecoder):
    """Bit-wise maximum a-posteriori decoding.

    :param encoder, gen_poly, rate, constraint_length, rsc, terminate: the code,
        as for `ViterbiDecoder`.
    :param hard_out: return bits rather than LLRs.
    :param algorithm: `"map"`, `"log"` or `"maxlog"`.

    Call with `(llr_ch, llr_a=None)`: channel LLRs `[..., n]` and optional a
    priori LLRs of the `k + mu` (terminated) or `k` trellis inputs.
    """

    def __init__(self, encoder=None, gen_poly=None, rate: float = 1 / 2,
                 constraint_length: int = 3, rsc: bool = False, terminate: bool = False,
                 hard_out: bool = True, algorithm: str = "map",
                 dtype: torch.dtype = torch.float32, device: torch.device | str | None = None):
        super().__init__(encoder, gen_poly, rate, constraint_length, rsc, terminate, dtype, device)
        if algorithm not in ("map", "log", "maxlog"):
            raise ValueError("algorithm must be one of map, log or maxlog")
        self.hard_out = hard_out
        self.algorithm = algorithm

    def _combine(self, x: Tensor, dim: int) -> Tensor:
        """The semiring sum: plain sum, log-sum-exp or max."""
        if self.algorithm == "map":
            return x.sum(dim=dim)
        if self.algorithm == "log":
            return torch.logsumexp(x, dim=dim)
        return x.max(dim=dim).values

    def _times(self, a: Tensor, b: Tensor) -> Tensor:
        """The semiring product: product, or sum in the log domain."""
        return a * b if self.algorithm == "map" else a + b

    def _normalise(self, x: Tensor) -> Tensor:
        """Keep probabilities from under- or overflowing; logs need nothing."""
        return x / x.sum(dim=-1, keepdim=True) if self.algorithm == "map" else x

    def forward(self, llr_ch: Tensor, llr_a: Tensor | None = None) -> Tensor:
        y = self._setup(llr_ch).to(self._dtype)
        tr = self.trellis
        batch, num_syms = y.shape[:2]
        ns, dev = tr.ns, y.device
        llr_a = (torch.zeros(batch, num_syms, dtype=self._dtype, device=dev) if llr_a is None
                 else llr_a.reshape(batch, num_syms).to(self._dtype))
        x = y.reshape(batch, num_syms * tr.conv_n)
        needs_grad = torch.is_grad_enabled() and (x.requires_grad or llr_a.requires_grad)
        if engine.runs(x) and (self.hard_out or not needs_grad):
            llr = engine.decode_bcjr(x.detach(), llr_a.detach().contiguous(), tr.to_nodes,
                                     tr.op_by_fromnode, tr.conv_n, self.algorithm,
                                     self.terminate, tr.from_nodes, tr.op_by_tonode,
                                     tr.ip_by_tonode)[:, :self.k]
            if self.hard_out:
                llr = (llr > 0.0).to(self._dtype)
            return llr.reshape(*llr_ch.shape[:-1], self.k)
        log_domain = self.algorithm != "map"

        # gamma[b, t, s, u]: the branch metric from state s on input u, in the
        # log domain: half the LLR-weighted signs of its output and input bits.
        # A positive LLR favours a 1, whose sign is -1, hence the minus.
        sym_metric = -0.5 * (y @ self._symbol_signs(dev).T)  # [b, t, 2^conv_n]
        input_signs = torch.tensor([1.0, -1.0], dtype=self._dtype, device=dev)
        gamma = (sym_metric[:, :, tr.op_by_fromnode.long()]
                 - 0.5 * llr_a[:, :, None, None] * input_signs)
        if not log_domain:
            gamma = torch.exp(gamma)

        zero, one = (-math.inf, 0.0) if log_domain else (0.0, 1.0)
        start = torch.full((batch, ns), zero, dtype=self._dtype, device=dev)
        start[:, 0] = one

        # Forward: alpha[t + 1][j] = sum over the branches i -> j.
        from_nodes, ip_by_tonode = tr.from_nodes.long(), tr.ip_by_tonode.long()
        alphas = [start]
        for t in range(num_syms):
            branch = self._times(alphas[-1][:, from_nodes], gamma[:, t, from_nodes, ip_by_tonode])
            alphas.append(self._normalise(self._combine(branch, dim=-1)))

        # Backward: beta[t][s] = sum over the inputs u of s, and the output LLRs.
        if self.terminate:
            beta = start
        else:
            beta = torch.full((batch, ns), math.log(1.0 / ns) if log_domain else 1.0 / ns,
                              dtype=self._dtype, device=dev)
        to_nodes = tr.to_nodes.long()
        llrs = [None] * num_syms
        for t in range(num_syms - 1, -1, -1):
            through = self._times(gamma[:, t], beta[:, to_nodes])  # [b, ns, 2]
            joint = self._times(alphas[t].unsqueeze(-1), through)
            p0, p1 = self._combine(joint[..., 0], -1), self._combine(joint[..., 1], -1)
            llrs[t] = torch.log(p1 / p0) if not log_domain else p1 - p0
            beta = self._normalise(self._combine(through, dim=-1))

        llr = torch.stack(llrs, dim=-1)[:, :self.k]
        if self.hard_out:
            llr = (llr > 0.0).to(self._dtype)
        return llr.reshape(*llr_ch.shape[:-1], self.k)

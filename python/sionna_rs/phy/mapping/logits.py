"""Between logits on constellation points and LLRs on bits, and the moments of
the distribution the logits describe.

Follows `SymbolLogits2LLRs`, `LLRs2SymbolLogits` and `SymbolLogits2Moments` in
Sionna 2.2.1's `sionna/phy/mapping.py`. Plain PyTorch: gathers, log-sum-exps
and softmaxes over a few points, differentiated by autograd.

An LLR is ln(Pr(b=1) / Pr(b=0)), Sionna's convention, so that it is a logit.
With `s(c)_k` = +1 where bit k of point c's label is 1 and -1 where it is 0,
the bits' LLRs `p` give point c the log-probability

    ln Pr(c | p) = sum_k log_sigmoid(s(c)_k * p_k).
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sionna_rs.phy.mapping.constellation import Constellation, _labels, check_or_create


def _signs(num_bits: int) -> Tensor:
    """`[2**num_bits, num_bits]`: +1 where a label bit is 1, -1 where it is 0."""
    return (2 * _labels(num_bits) - 1).to(torch.float32)


def _symbol_log_prior(signs: Tensor, prior: Tensor) -> Tensor:
    """ln Pr(c | p) for every point, `[..., 2**K]`, from bit LLRs `[..., K]`."""
    return F.logsigmoid(signs.to(prior) * prior.unsqueeze(-2)).sum(-1)


class SymbolLogits2LLRs(nn.Module):
    """LLRs on bits from logits on constellation points, or hard decisions.

    :param method: "app" (exact) or "maxlog".
    :param num_bits_per_symbol: bits per point, K.
    :param hard_out: return hard-decided bits (1 where the LLR is positive).

    Inputs:
    - `logits`: `[..., n, 2**K]`, unnormalised log-probabilities z(c);
    - `prior`: None, or bit LLRs `[K]` for every symbol, or broadcastable to
      `[..., n, K]`.

    Output: `[..., n, K]`. Bit i's LLR is

        app:     ln sum_{c: bit i = 1} e^{z(c) + ln Pr(c|p)} - ln sum_{c: bit i = 0} (...)
        maxlog:  max_{c: bit i = 1} (z(c) + ln Pr(c|p)) - max_{c: bit i = 0} (...)
    """

    def __init__(self, method: str, num_bits_per_symbol: int, hard_out: bool = False,
                 device: torch.device | str | None = None):
        super().__init__()
        if method not in ("app", "maxlog"):
            raise ValueError(f"method must be app or maxlog, got {method!r}")
        self.maxlog = method == "maxlog"
        self.num_bits_per_symbol = num_bits_per_symbol
        self.hard_out = hard_out
        # points[b][:, i]: the points whose bit i is b, `[2**(K-1), K]`.
        labels = _labels(num_bits_per_symbol)
        points = [torch.stack([torch.nonzero(labels[:, i] == b).flatten()
                               for i in range(num_bits_per_symbol)], dim=1) for b in (0, 1)]
        self.register_buffer("c0", points[0].to(device))
        self.register_buffer("c1", points[1].to(device))
        self.register_buffer("signs", _signs(num_bits_per_symbol).to(device))

    def forward(self, logits: Tensor, prior: Tensor | None = None) -> Tensor:
        if prior is not None:
            logits = logits + _symbol_log_prior(self.signs, prior)
        # Each bit's two sets of points: `[..., n, 2**(K-1), K]`.
        z0, z1 = logits[..., self.c0], logits[..., self.c1]
        if self.maxlog:
            llr = z1.amax(-2) - z0.amax(-2)
        else:
            llr = z1.logsumexp(-2) - z0.logsumexp(-2)
        return (llr > 0).to(llr.dtype) if self.hard_out else llr


class LLRs2SymbolLogits(nn.Module):
    """Logits on constellation points from LLRs on bits, or hard decisions.

    :param num_bits_per_symbol: bits per point, K.
    :param hard_out: return the most likely point's index instead.

    Input: `[..., n, K]` LLRs. Output: `[..., n, 2**K]`, the log-probability
    ln Pr(c | LLRs) of every point; with `hard_out`, `[..., n]` indices,
    `torch.int32`.
    """

    def __init__(self, num_bits_per_symbol: int, hard_out: bool = False,
                 device: torch.device | str | None = None):
        super().__init__()
        self.hard_out = hard_out
        self.register_buffer("signs", _signs(num_bits_per_symbol).to(device))

    def forward(self, llrs: Tensor) -> Tensor:
        logits = _symbol_log_prior(self.signs, llrs)
        return logits.argmax(-1).to(torch.int32) if self.hard_out else logits


class SymbolLogits2Moments(nn.Module):
    """The mean and variance of the distribution that logits describe on a
    constellation.

    :param constellation_type: "qam" or "pam", with `num_bits_per_symbol`; or
        give `constellation` instead.

    Input: `[..., n, 2**K]` logits. With Pr(c) = softmax(logits), outputs
    `mean` = sum_c Pr(c) c (`[..., n]`, complex) and
    `var` = sum_c Pr(c) |c - mean|^2 (`[..., n]`, real).
    """

    def __init__(self, constellation_type: str | None = None,
                 num_bits_per_symbol: int | None = None,
                 constellation: Constellation | None = None,
                 dtype: torch.dtype = torch.complex64,
                 device: torch.device | str | None = None):
        super().__init__()
        self.constellation = check_or_create(constellation_type, num_bits_per_symbol,
                                             constellation, dtype, device)

    def forward(self, logits: Tensor) -> tuple[Tensor, Tensor]:
        p = logits.softmax(-1)
        points = self.constellation()
        mean = (p * points).sum(-1, keepdim=True)
        var = (p * (points - mean).abs().square()).sum(-1)
        return mean.squeeze(-1), var

"""Computes LLRs (or hard decisions) on bits from received symbols.

Follows `Demapper` in Sionna 2.2.1's `sionna/phy/mapping.py`.

Two paths compute the same LLRs:
- the Rust engine (`sionna_rs._ops.phy.mapping`), with hand-derived gradients
  to `y` and `no` and fused GPU kernels; the maths is in
  `src/phy/mapping/demap.rs`. It is used whenever it can be;
- plain PyTorch, Sionna's own formulation: the exponents -|y - c|^2 / no fed to
  `SymbolLogits2LLRs`, differentiated by autograd. It is used for priors on the
  bits, for gradients to a trainable constellation, and on a GPU the kernels
  do not cover (an odd number of bits, more than 8, or double precision).
"""

import torch
from torch import Tensor, nn

from sionna_rs._ops.phy.mapping import demap, runs
from sionna_rs.phy.mapping.constellation import Constellation, check_or_create
from sionna_rs.phy.mapping.logits import SymbolLogits2LLRs


class Demapper(nn.Module):
    """LLRs on the bits of received symbols, or hard decisions.

    :param demapping_method: "app" (exact) or "maxlog".
    :param constellation_type: "qam" or "pam", with `num_bits_per_symbol`; or
        give `constellation` instead.
    :param hard_out: return hard-decided bits (1 where the LLR is positive)
        instead of LLRs.

    Inputs:
    - `y`: `[..., n]` complex, received symbols;
    - `no`: scalar or broadcastable to `y`, real, the noise variance;
    - `prior`: None, or LLRs on the bits as prior knowledge, `[K]` for every
      symbol or broadcastable to `[..., n, K]`.

    Output: `[..., n * K]` real. An LLR is ln(Pr(b=1) / Pr(b=0)), Sionna's sign
    convention, so that it is a logit.

    Gradients flow to `y`, `no`, `prior` and a trainable constellation's
    points.
    """

    def __init__(self, demapping_method: str, constellation_type: str | None = None,
                 num_bits_per_symbol: int | None = None,
                 constellation: Constellation | None = None, hard_out: bool = False,
                 dtype: torch.dtype = torch.complex64,
                 device: torch.device | str | None = None):
        super().__init__()
        if demapping_method not in ("app", "maxlog"):
            raise ValueError(f"demapping_method must be app or maxlog, got {demapping_method!r}")
        self.maxlog = demapping_method == "maxlog"
        self.constellation = check_or_create(constellation_type, num_bits_per_symbol,
                                             constellation, dtype, device)
        self.logits2llrs = SymbolLogits2LLRs(demapping_method,
                                             self.constellation.num_bits_per_symbol,
                                             device=device)
        self.hard_out = hard_out

    def forward(self, y: Tensor, no: Tensor | float, prior: Tensor | None = None) -> Tensor:
        points = self.constellation()
        if y.dtype != points.dtype:
            raise TypeError(f"y ({y.dtype}) and the constellation ({points.dtype}) "
                            f"must have the same dtype")
        no = torch.as_tensor(no, dtype=y.real.dtype, device=y.device)
        # As Sionna: a zero noise variance becomes the smallest normal float.
        no = no.clamp_min(torch.finfo(no.dtype).tiny)

        trains_points = points.requires_grad and torch.is_grad_enabled()
        if prior is None and not trains_points and runs(y, points):
            llr = demap(y, no, points.detach(), self.maxlog)
        else:
            z = -(y.unsqueeze(-1) - points).abs().square() / no.unsqueeze(-1)
            llr = self.logits2llrs(z, prior).flatten(-2)
        return (llr > 0).to(llr.dtype) if self.hard_out else llr

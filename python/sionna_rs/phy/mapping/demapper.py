"""Computes LLRs (or hard decisions) on bits from received symbols.

Follows `Demapper` in Sionna 2.2.1's `sionna/phy/mapping.py`. The LLRs and
their gradients come from the Rust engine (`sionna_rs._ops.phy.mapping`); the
maths is in `src/phy/mapping/demap.rs`.
"""

import torch
from torch import Tensor, nn

from sionna_rs._ops.phy.mapping import demap
from sionna_rs.phy.mapping.constellation import Constellation, check_or_create


class Demapper(nn.Module):
    """LLRs on the bits of received symbols, or hard decisions.

    :param demapping_method: "app" (exact) or "maxlog".
    :param constellation_type: "qam" or "pam", with `num_bits_per_symbol`; or
        give `constellation` instead.
    :param hard_out: return hard-decided bits (1 where the LLR is positive)
        instead of LLRs.

    Inputs:
    - `y`: `[..., n]` complex, received symbols;
    - `no`: scalar or broadcastable to `y`, real, the noise variance.

    Output: `[..., n * num_bits_per_symbol]` real. An LLR is
    ln(Pr(b=1) / Pr(b=0)), Sionna's sign convention, so that it is a logit.

    Gradients flow to `y` and `no`. Not yet supported: priors on the bits, and
    gradients with respect to a trainable constellation.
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
        self.hard_out = hard_out

    def forward(self, y: Tensor, no: Tensor | float, prior: Tensor | None = None) -> Tensor:
        if prior is not None:
            raise NotImplementedError("priors on the bits are not supported yet")
        points = self.constellation()
        if points.requires_grad and torch.is_grad_enabled():
            raise NotImplementedError(
                "gradients with respect to the constellation are not supported yet")

        no = torch.as_tensor(no, dtype=y.real.dtype, device=y.device)
        # As Sionna: a zero noise variance becomes the smallest normal float.
        no = no.clamp_min(torch.finfo(no.dtype).tiny)
        llr = demap(y, no, points.detach(), self.maxlog)
        return (llr > 0).to(llr.dtype) if self.hard_out else llr

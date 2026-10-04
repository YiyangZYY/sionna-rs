"""Computes log-probabilities (or hard decisions) on constellation points from
received symbols.

Follows `SymbolDemapper` in Sionna 2.2.1's `sionna/phy/mapping.py`. Plain
PyTorch: a softmax over the points, differentiated by autograd.
"""

import torch
from torch import Tensor, nn

from sionna_rs.phy.mapping.constellation import Constellation, check_or_create


class SymbolDemapper(nn.Module):
    """Normalised log-probabilities of the constellation points, or hard
    decisions.

    :param constellation_type: "qam" or "pam", with `num_bits_per_symbol`; or
        give `constellation` instead.
    :param hard_out: return the most likely point's index instead.

    Inputs:
    - `y`: `[..., n]` complex, received symbols;
    - `no`: scalar or broadcastable to `y`, real, the noise variance;
    - `prior`: None, or log-probabilities of the points, `[2**K]` for every
      symbol or broadcastable to `[..., n, 2**K]`.

    Output: `[..., n, 2**K]`, ln Pr(c | y, prior) = log_softmax over c of
    -|y - c|^2 / no + prior(c); with `hard_out`, `[..., n]` indices,
    `torch.int32`.
    """

    def __init__(self, constellation_type: str | None = None,
                 num_bits_per_symbol: int | None = None,
                 constellation: Constellation | None = None, hard_out: bool = False,
                 dtype: torch.dtype = torch.complex64,
                 device: torch.device | str | None = None):
        super().__init__()
        self.constellation = check_or_create(constellation_type, num_bits_per_symbol,
                                             constellation, dtype, device)
        self.hard_out = hard_out

    def forward(self, y: Tensor, no: Tensor | float, prior: Tensor | None = None) -> Tensor:
        no = torch.as_tensor(no, dtype=y.real.dtype, device=y.device)
        # As Sionna: a zero noise variance becomes the smallest normal float.
        no = no.clamp_min(torch.finfo(no.dtype).tiny)
        z = -(y.unsqueeze(-1) - self.constellation()).abs().square() / no.unsqueeze(-1)
        if prior is not None:
            z = z + prior
        return z.argmax(-1).to(torch.int32) if self.hard_out else z.log_softmax(-1)

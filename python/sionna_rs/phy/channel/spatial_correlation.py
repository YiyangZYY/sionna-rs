"""Spatial correlation of MIMO channel matrices.

Follows `KroneckerModel` and `PerColumnModel` in Sionna 2.2.1's
`sionna/phy/channel/spatial_correlation.py` (kind a, plain PyTorch).

Both colour an uncorrelated channel `H` (`[..., M, K]`, i.i.d. `CN(0, 1)`)
with square roots of correlation matrices. Like Sionna, the square root is the
lower Cholesky factor `L` (`R = L L^H`), so `R` must be positive definite.
"""

import torch
from torch import Tensor, nn


class KroneckerModel(nn.Module):
    """`H_corr = R_rx^(1/2) H R_tx^(1/2)`.

    :param r_tx: transmit correlation, `[..., K, K]`, or None for none.
    :param r_rx: receive correlation, `[..., M, M]`, or None for none.
        Both broadcast against `h`'s batch dimensions.

    Input: `h`, `[..., M, K]` complex. Output: `[..., M, K]`.
    """

    def __init__(self, r_tx: Tensor | None = None, r_rx: Tensor | None = None):
        super().__init__()
        self.register_buffer("r_tx", r_tx)
        self.register_buffer("r_rx", r_rx)

    def forward(self, h: Tensor) -> Tensor:
        if self.r_tx is not None:
            l_tx = torch.linalg.cholesky(self.r_tx.to(h.dtype))
            h = h @ l_tx.mH
        if self.r_rx is not None:
            l_rx = torch.linalg.cholesky(self.r_rx.to(h.dtype))
            h = l_rx @ h
        return h


class PerColumnModel(nn.Module):
    """Each column `k` of `H` gets its own receive correlation:
    `h_k_corr = R_k^(1/2) h_k`. Typical for single-antenna users seen by a
    base station with `M` antennas.

    :param r_rx: receive correlations, `[..., K, M, M]` (one per column), or
        None for none. Broadcasts against `h`'s batch dimensions.

    Input: `h`, `[..., M, K]` complex. Output: `[..., M, K]`.
    """

    def __init__(self, r_rx: Tensor | None = None):
        super().__init__()
        self.register_buffer("r_rx", r_rx)

    def forward(self, h: Tensor) -> Tensor:
        if self.r_rx is None:
            return h
        l_rx = torch.linalg.cholesky(self.r_rx.to(h.dtype))  # [..., K, M, M]
        columns = h.mT.unsqueeze(-1)  # [..., K, M, 1]
        return (l_rx @ columns).squeeze(-1).mT

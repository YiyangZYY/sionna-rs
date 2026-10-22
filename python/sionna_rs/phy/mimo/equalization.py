"""Linear MIMO equalizers: LMMSE, zero-forcing (ZF) and matched filter (MF).

Follows `lmmse_matrix`, `lmmse_equalizer`, `zf_equalizer` and `mf_equalizer`
in Sionna 2.2.1's `sionna/phy/mimo/equalization.py` (kind a, plain PyTorch).
"""

import torch
from torch import Tensor

from sionna_rs.phy.mimo.utils import whiten_channel

__all__ = [
    "lmmse_matrix",
    "lmmse_equalizer",
    "zf_equalizer",
    "mf_equalizer",
]


def lmmse_matrix(h: Tensor, s: Tensor | None = None) -> Tensor:
    """MIMO LMMSE equalization matrix `G = H^H (H H^H + S)^{-1}` (or
    `(H^H H + I)^{-1} H^H` when `s is None`).

    :param h: `[..., M, K]` complex channel matrices.
    :param s: `[..., M, M]` complex noise covariance matrices, or None for `I_M`.
    :return: `[..., K, M]` complex LMMSE matrices.
    """
    if s is not None:
        hhs = h @ h.mH + s.to(dtype=h.dtype)
        chol, _ = torch.linalg.cholesky_ex(hhs, check_errors=False)
        y = torch.linalg.solve_triangular(chol, h, upper=False)
        g_t = torch.linalg.solve_triangular(chol.mH, y, upper=True)
        return g_t.mH

    k = h.shape[-1]
    eye = torch.eye(k, dtype=h.dtype, device=h.device)
    hhs = h.mH @ h + eye
    chol, _ = torch.linalg.cholesky_ex(hhs, check_errors=False)
    y = torch.linalg.solve_triangular(chol, h.mH, upper=False)
    return torch.linalg.solve_triangular(chol.mH, y, upper=True)


def lmmse_equalizer(
    y: Tensor,
    h: Tensor,
    s: Tensor,
    whiten_interference: bool = True,
) -> tuple[Tensor, Tensor]:
    """MIMO LMMSE equalizer returning `(x_hat, no_eff)` of shapes `[..., K]`."""
    s = s.to(dtype=h.dtype)
    y = y.to(dtype=h.dtype)
    if whiten_interference:
        y, h = whiten_channel(y, h, s, return_s=False)
        g = lmmse_matrix(h, s=None)
    else:
        g = lmmse_matrix(h, s)
    gy = (g @ y.unsqueeze(-1)).squeeze(-1)
    d = torch.diagonal(g @ h, dim1=-2, dim2=-1)
    x_hat = gy / d
    no_eff = (1.0 / d - 1.0).real
    return x_hat, no_eff


def zf_equalizer(y: Tensor, h: Tensor, s: Tensor) -> tuple[Tensor, Tensor]:
    """MIMO zero-forcing equalizer returning `(x_hat, no_eff)` of shapes `[..., K]`."""
    s = s.to(dtype=h.dtype)
    y = y.to(dtype=h.dtype)
    g = torch.linalg.pinv(h)
    x_hat = (g @ y.unsqueeze(-1)).squeeze(-1)
    no_eff = torch.diagonal(g @ s @ g.mH, dim1=-2, dim2=-1).real
    return x_hat, no_eff


def mf_equalizer(y: Tensor, h: Tensor, s: Tensor) -> tuple[Tensor, Tensor]:
    """MIMO matched-filter equalizer returning `(x_hat, no_eff)` of shapes `[..., K]`."""
    s = s.to(dtype=h.dtype)
    y = y.to(dtype=h.dtype)
    hth_diag = torch.diagonal(h.mH @ h, dim1=-2, dim2=-1)
    g = h.mH / hth_diag.unsqueeze(-1)
    x_hat = (g @ y.unsqueeze(-1)).squeeze(-1)
    gsg = g @ s @ g.mH
    gh = g @ h
    k = gh.shape[-1]
    eye = torch.eye(k, dtype=gsg.dtype, device=gsg.device)
    diff = eye - gh
    no_eff = torch.abs(torch.diagonal(diff @ diff.mH + gsg, dim1=-2, dim2=-1))
    return x_hat, no_eff

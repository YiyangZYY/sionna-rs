"""MIMO transmit precoding functions: RZF, CBF, DFT grid of beams, power normalization.

Follows `sionna/phy/mimo/precoding.py` in Sionna 2.2.1 (kind a, plain PyTorch).
"""

from collections.abc import Sequence
import math

import torch
from torch import Tensor

__all__ = [
    "rzf_precoding_matrix",
    "cbf_precoding_matrix",
    "rzf_precoder",
    "grid_of_beams_dft_ula",
    "grid_of_beams_dft",
    "flatten_precoding_mat",
    "normalize_precoding_power",
]


def _real_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.complex128 else torch.float32


def rzf_precoding_matrix(h: Tensor, alpha: float | Tensor = 0.0) -> Tensor:
    """Regularized zero-forcing (RZF) precoding matrix `G = V D` (`[..., M, K]`)
    from channel `h` (`[..., K, M]`), with unit-norm columns."""
    cdtype = h.dtype
    g = h @ h.mH
    alpha_t = torch.as_tensor(alpha, dtype=cdtype, device=h.device)
    while alpha_t.ndim < g.ndim:
        alpha_t = alpha_t.unsqueeze(-1)

    k = g.shape[-1]
    eye = torch.eye(k, dtype=cdtype, device=g.device)
    g = g + alpha_t * eye

    chol, _ = torch.linalg.cholesky_ex(g, check_errors=False)
    y = torch.linalg.solve_triangular(chol, h, upper=False)
    v = torch.linalg.solve_triangular(chol.mH, y, upper=True).mH

    norm = (v.real.square() + v.imag.square()).sum(dim=-2, keepdim=True).sqrt()
    return torch.where(norm > 0, v / norm, v)


def cbf_precoding_matrix(h: Tensor) -> Tensor:
    """Conjugate beamforming (CBF) precoding matrix `G = H^H D` (`[..., M, K]`),
    with unit-norm columns."""
    g = h.mH
    norm = (g.real.square() + g.imag.square()).sum(dim=-2, keepdim=True).sqrt()
    return torch.where(norm > 0, g / norm, g)


def rzf_precoder(
    x: Tensor,
    h: Tensor,
    alpha: float | Tensor = 0.0,
    return_precoding_matrix: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Applies RZF precoding `G x` to `x` (`[..., K]`) for channel `h` (`[..., K, M]`)."""
    g = rzf_precoding_matrix(h, alpha=alpha)
    x_precoded = (g @ x.to(g.dtype).unsqueeze(-1)).squeeze(-1)
    if return_precoding_matrix:
        return x_precoded, g
    return x_precoded


def grid_of_beams_dft_ula(
    num_ant: int,
    oversmpl: int = 1,
    dtype: torch.dtype = torch.complex64,
    device: torch.device | str | None = None,
) -> Tensor:
    """DFT Grid-of-Beams coefficients `[num_ant * oversmpl, num_ant]` for a ULA."""
    rdtype = _real_dtype(dtype)
    oversmpl = int(oversmpl)
    beam_ind = torch.arange(num_ant * oversmpl, dtype=rdtype, device=device).unsqueeze(-1)
    ant_ind = torch.arange(num_ant, dtype=rdtype, device=device).unsqueeze(0)
    phases = 2.0 * math.pi * beam_ind * ant_ind / (num_ant * oversmpl)
    return torch.complex(torch.cos(phases), torch.sin(phases)) / math.sqrt(num_ant)


def flatten_precoding_mat(precoding_mat: Tensor, by_column: bool = True) -> Tensor:
    """Flattens `[..., num_ant_v, num_ant_h]` to `[..., num_ant_v * num_ant_h]`."""
    if by_column:
        precoding_mat = precoding_mat.mT
    return precoding_mat.reshape(*precoding_mat.shape[:-2], -1)


def grid_of_beams_dft(
    num_ant_v: int,
    num_ant_h: int,
    oversmpl_v: int = 1,
    oversmpl_h: int = 1,
    dtype: torch.dtype = torch.complex64,
    device: torch.device | str | None = None,
) -> Tensor:
    """2D DFT Grid-of-Beams `[num_ant_v * oversmpl_v, num_ant_h * oversmpl_h, num_ant_v * num_ant_h]`."""
    gob_v = grid_of_beams_dft_ula(num_ant_v, oversmpl=oversmpl_v, dtype=dtype, device=device)
    gob_h = grid_of_beams_dft_ula(num_ant_h, oversmpl=oversmpl_h, dtype=dtype, device=device)
    coef_vh = gob_h[None, :, None, :] * gob_v[:, None, :, None]
    return flatten_precoding_mat(coef_vh)


def normalize_precoding_power(
    precoding_vec: Tensor,
    tx_power_list: Sequence[float] | None = None,
) -> Tensor:
    """Normalizes each row of `precoding_vec` (`[N, M]` or `[M]`) to power 1
    or to `tx_power_list`."""
    rdtype = _real_dtype(precoding_vec.dtype)
    if precoding_vec.ndim == 1:
        precoding_vec = precoding_vec.unsqueeze(0)

    if tx_power_list is None:
        tx_power_list = [1.0] * precoding_vec.shape[0]
    if any(p < 0 for p in tx_power_list):
        raise ValueError("Transmit powers must be nonnegative.")

    norms = torch.linalg.vector_norm(precoding_vec, dim=1, keepdim=True)
    if (norms == 0).any():
        raise ValueError("Precoding vectors with zero norm cannot be normalized to a given power.")

    tx_power = torch.as_tensor(tx_power_list, dtype=rdtype, device=precoding_vec.device).unsqueeze(-1)
    return (precoding_vec / norms) * torch.sqrt(tx_power)

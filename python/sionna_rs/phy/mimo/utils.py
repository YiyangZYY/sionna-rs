"""MIMO utility functions: complex-to-real transforms, whitening, and list-to-LLR.

Follows `sionna/phy/mimo/utils.py` in Sionna 2.2.1 (kind a, plain PyTorch).
"""

import torch
from torch import Tensor, nn

__all__ = [
    "complex2real_vector",
    "real2complex_vector",
    "complex2real_matrix",
    "real2complex_matrix",
    "complex2real_covariance",
    "real2complex_covariance",
    "complex2real_channel",
    "real2complex_channel",
    "whiten_channel",
    "List2LLR",
    "List2LLRSimple",
]


def complex2real_vector(z: Tensor) -> Tensor:
    """Stacks real and imaginary parts `[..., M]` -> `[..., 2M]`."""
    return torch.cat([z.real, z.imag], dim=-1)


def real2complex_vector(z: Tensor) -> Tensor:
    """Combines `[..., 2M]` real vector back into `[..., M]` complex."""
    x, y = z.chunk(2, dim=-1)
    return torch.complex(x, y)


def complex2real_matrix(z: Tensor) -> Tensor:
    """Transforms `[..., M, K]` complex matrix into `[[X, -Y], [Y, X]]` (`[..., 2M, 2K]`)."""
    x, y = z.real, z.imag
    return torch.cat([torch.cat([x, -y], dim=-1), torch.cat([y, x], dim=-1)], dim=-2)


def real2complex_matrix(z: Tensor) -> Tensor:
    """Extracts `[..., M, K]` complex matrix from `[..., 2M, 2K]` real equivalent."""
    m, k = z.shape[-2] // 2, z.shape[-1] // 2
    return torch.complex(z[..., :m, :k], z[..., m:, :k])


def complex2real_covariance(r: Tensor) -> Tensor:
    """Real-valued equivalent covariance `0.5 * [[Re(R), -Im(R)], [Im(R), Re(R)]]`."""
    return complex2real_matrix(r) * 0.5


def real2complex_covariance(q: Tensor) -> Tensor:
    """Inverse of `complex2real_covariance`."""
    return real2complex_matrix(q) * 2.0


def complex2real_channel(y: Tensor, h: Tensor, s: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Transforms `(y, H, S)` into their real-valued equivalent `(yr, Hr, Sr)`."""
    return complex2real_vector(y), complex2real_matrix(h), complex2real_covariance(s)


def real2complex_channel(y: Tensor, h: Tensor, s: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Transforms real-valued `(yr, Hr, Sr)` back into complex `(y, H, S)`."""
    return real2complex_vector(y), real2complex_matrix(h), real2complex_covariance(s)


def whiten_channel(
    y: Tensor,
    h: Tensor,
    s: Tensor,
    return_s: bool = True,
) -> tuple[Tensor, ...]:
    """Whitens `y = H x + n` (`E[n n^H] = S`) by multiplying on the left by `L^{-1}`,
    where `S = L L^H` is the Cholesky factor of `S`."""
    chol, _ = torch.linalg.cholesky_ex(s, check_errors=False)
    yw = torch.linalg.solve_triangular(chol, y.unsqueeze(-1), upper=False).squeeze(-1)
    hw = torch.linalg.solve_triangular(chol, h, upper=False)
    if return_s:
        m = s.shape[-2]
        sw = torch.eye(m, dtype=s.dtype, device=s.device).expand(*s.shape[:-2], m, m)
        return yw, hw, sw
    return yw, hw


class List2LLR(nn.Module):
    """Abstract base class for converting a list of candidate MIMO paths to LLRs."""

    def forward(
        self,
        y: Tensor,
        r: Tensor,
        dists: Tensor,
        path_inds: Tensor,
        path_syms: Tensor,
    ) -> Tensor:
        raise NotImplementedError


class List2LLRSimple(List2LLR):
    """Max-log LLR computation from a list of candidate MIMO solutions.

    For each bit `(k, i)`:
    `LLR(k, i) = clip(min_{j: b_{k,i}=0} d_j - min_{j: b_{k,i}=1} d_j, ±llr_clip_val)`.
    """

    def __init__(
        self,
        num_bits_per_symbol: int,
        llr_clip_val: float = 20.0,
        device=None,
    ) -> None:
        super().__init__()
        self._num_bits = int(num_bits_per_symbol)
        self._llr_clip_val = float(llr_clip_val)
        shifts = torch.arange(self._num_bits - 1, -1, -1, dtype=torch.int64, device=device)
        self.register_buffer("_shifts", shifts, persistent=False)

    @property
    def llr_clip_val(self) -> float:
        return self._llr_clip_val

    @llr_clip_val.setter
    def llr_clip_val(self, value: float) -> None:
        self._llr_clip_val = float(value)

    def forward(
        self,
        y: Tensor,
        r: Tensor,
        dists: Tensor,
        path_inds: Tensor,
        path_syms: Tensor,
    ) -> Tensor:
        if not y.is_complex():
            dists = dists * 0.5

        shifts = self._shifts.to(path_inds.device)
        # bits: [..., num_paths, num_streams, num_bits_per_symbol]
        b1 = ((path_inds.to(torch.int64).unsqueeze(-1) >> shifts) & 1) == 1
        b0 = ~b1

        # Broadcast dists [..., num_paths] -> [..., num_paths, 1, 1]
        d = dists.unsqueeze(-1).unsqueeze(-1)
        d0 = torch.where(b0, d, float("inf"))
        d1 = torch.where(b1, d, float("inf"))

        l0 = d0.min(dim=-3).values
        l1 = d1.min(dim=-3).values
        return (l0 - l1).clamp(-self._llr_clip_val, self._llr_clip_val)

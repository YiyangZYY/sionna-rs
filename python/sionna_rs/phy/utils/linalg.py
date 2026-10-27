"""Batched matrix helpers built on the Cholesky factorisation.

Follows `inv_cholesky` and `matrix_pinv` in Sionna 2.2.1's
`sionna/phy/utils/linalg.py` (kind a, plain PyTorch).

Both assume their input is well conditioned, and neither checks the
factorisation: checking it would synchronise with the GPU and stop the calls
being captured in a CUDA graph.
"""

import torch
from torch import Tensor

__all__ = ["inv_cholesky", "matrix_pinv"]


def inv_cholesky(tensor: Tensor) -> Tensor:
    """`L^-1` for `[..., M, M]` Hermitian positive definite matrices `A = L L^H`.

    Whitening with `L^-1` turns a noise covariance `A` into the identity.
    """
    chol, _ = torch.linalg.cholesky_ex(tensor, check_errors=False)
    eye = torch.eye(chol.shape[-1], dtype=chol.dtype, device=chol.device)
    return torch.linalg.solve_triangular(chol, eye.expand_as(chol), upper=False)


def matrix_pinv(tensor: Tensor) -> Tensor:
    """Moore-Penrose pseudo inverse `(A^H A)^-1 A^H` of `[..., M, K]` matrices, `M >= K`.

    Returned with shape `[..., K, M]`, so `pinv(A) @ A` is the `K x K` identity.
    """
    a_h = tensor.mH
    chol, _ = torch.linalg.cholesky_ex(a_h @ tensor, check_errors=False)
    y = torch.linalg.solve_triangular(chol, a_h, upper=False)
    return torch.linalg.solve_triangular(chol.mH, y, upper=True)

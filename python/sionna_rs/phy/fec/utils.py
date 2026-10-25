"""FEC utility functions and synthetic LLR prior source.

Follows `sionna/phy/fec/utils.py` in Sionna 2.2.1 (kind a, plain PyTorch).
"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

__all__ = [
    "GaussianPriorSource",
    "llr2mi",
    "j_fun",
    "j_fun_inv",
    "bin2int",
    "int2bin",
    "int_mod_2",
]


class GaussianPriorSource(nn.Module):
    """Generates synthetic Bi-AWGN LLRs for an all-zero codeword from `no` or `mi`."""

    def __init__(
        self,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        self._dtype = dtype
        self._device = torch.device(device) if device is not None else None
        self._generator = generator

    def forward(
        self,
        output_shape: Sequence[int] | torch.Size,
        no: float | Tensor | None = None,
        mi: float | Tensor | None = None,
    ) -> Tensor:
        if no is None:
            if mi is None:
                raise ValueError("Either no or mi must be provided.")
            mi_t = torch.as_tensor(mi, dtype=self._dtype, device=self._device).clamp(1e-7, 1.0)
            mu_llr = j_fun_inv(mi_t)
            sigma_llr = torch.sqrt(2.0 * mu_llr)
        else:
            no_t = torch.as_tensor(no, dtype=self._dtype, device=self._device).clamp(min=1e-7)
            sigma_llr = torch.sqrt(4.0 / no_t)
            mu_llr = 0.5 * sigma_llr.square()

        noise = torch.randn(
            tuple(output_shape), dtype=self._dtype, device=self._device, generator=self._generator
        )
        return noise * sigma_llr - mu_llr


def llr2mi(llr: Tensor, s: Tensor | None = None, reduce_dims: bool = True) -> Tensor:
    """Approximates mutual information from LLRs (`ln(p(b=1)/p(b=0))`)."""
    if not llr.is_floating_point():
        raise TypeError("Dtype of llr must be a real-valued float.")
    llr_zero = (s.to(llr.dtype) * llr) if s is not None else llr
    llr_zero = llr_zero.clamp(-100.0, 100.0)
    x = torch.log2(1.0 + torch.exp(llr_zero))
    return (1.0 - x.mean()) if reduce_dims else (1.0 - x.mean(dim=-1))


def j_fun(mu: Tensor) -> Tensor:
    """Brannstrom J-function approximation relating LLR mean `mu` to mutual information."""
    mu = mu.clamp(1e-10, 1000.0)
    h1, h2, h3 = 0.3073, 0.8935, 1.1064
    return (1.0 - 2.0 ** (-h1 * (2.0 * mu) ** h2)) ** h3


def j_fun_inv(mi: Tensor) -> Tensor:
    """Inverse Brannstrom J-function approximation (clipped to `mu <= 20`)."""
    mi = mi.clamp(1e-10, 1.0)
    h1, h2, h3 = 0.3073, 0.8935, 1.1064
    mu = 0.5 * ((-1.0 / h1) * torch.log2(1.0 - mi ** (1.0 / h3))) ** (1.0 / h2)
    return mu.clamp(max=20.0)


def bin2int(arr: Sequence[int] | Tensor) -> int | None | Tensor:
    """Converts binary sequence/tensor (MSB first) to integer(s)."""
    if isinstance(arr, Tensor):
        shifts = torch.arange(arr.shape[-1] - 1, -1, -1, device=arr.device)
        return (arr.to(torch.int32) << shifts).sum(dim=-1)
    if len(arr) == 0:
        return None
    return int("".join(str(x) for x in arr), 2)


def int2bin(num: int | Tensor, length: int) -> list[int] | Tensor:
    """Converts non-negative integer(s) to MSB-first binary representation of `length`."""
    if length < 0:
        raise ValueError("length should be non-negative.")
    if isinstance(num, Tensor):
        if length == 0:
            return torch.zeros((*num.shape, 0), dtype=torch.int32, device=num.device)
        shifts = torch.arange(length - 1, -1, -1, device=num.device)
        return (num.to(torch.int32).unsqueeze(-1) >> shifts) % 2
    if num < 0:
        raise ValueError("Input integer should be non-negative.")
    return [int(x) for x in format(num, f"0{length}b")[-length:]] if length else []


def int_mod_2(x: Tensor) -> Tensor:
    """Modulo 2 (bitwise `& 1` for ints; round-and-fmod for floats)."""
    if x.dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
        return x & 1
    return torch.fmod(torch.abs(torch.round(x)), 2.0)

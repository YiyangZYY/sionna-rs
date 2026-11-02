"""Convolution, unitary DFTs and spectral measurements.

Follows `sionna/phy/signal/utils.py` in Sionna 2.2.1 (kind a, plain PyTorch).
The precision follows the inputs rather than a global setting: a result is
complex if either input is, and double if either input is.

`empirical_psd` returns the spectrum only; plotting stays out of the engine.
"""

import math

import torch
from torch import Tensor

__all__ = ["convolve", "fft", "ifft", "empirical_psd", "empirical_aclr"]


def _common_real_dtype(*tensors: Tensor) -> torch.dtype:
    double = any(t.dtype in (torch.float64, torch.complex128) for t in tensors)
    return torch.float64 if double else torch.float32


def convolve(inp: Tensor, ker: Tensor, padding: str = "full", axis: int = -1) -> Tensor:
    """Convolve `inp` with the 1D kernel `ker` along `axis`.

    :param inp: `[..., N, ...]`, real or complex.
    :param ker: `[K]`, real or complex, with `K <= N`.
    :param padding: `"full"` (length `N + K - 1`), `"same"` (length `N`, the
        input centred on kernel index `(K - 1) // 2`) or `"valid"` (length
        `N - K + 1`, only where the two overlap completely).
    """
    padding = padding.lower()
    if padding not in ("full", "same", "valid"):
        raise ValueError(f"padding must be 'full', 'same' or 'valid', got {padding!r}")
    if ker.dim() != 1:
        raise ValueError("ker must be one-dimensional")
    real = _common_real_dtype(inp, ker)
    is_complex = inp.is_complex() or ker.is_complex()

    x = inp.movedim(axis, -1)
    batch_shape, n = x.shape[:-1], x.shape[-1]
    k = ker.shape[0]
    if k > n:
        raise ValueError(f"the kernel ({k}) must not be longer than the input ({n})")

    # conv1d correlates, so flip the kernel. Real and imaginary parts are
    # convolved separately, which works on every device and dtype.
    cdtype = torch.complex128 if real == torch.float64 else torch.complex64
    as_common = lambda t: t.to(cdtype if t.is_complex() else real)  # noqa: E731
    parts = lambda t: (t.real, t.imag) if t.is_complex() else (t, None)  # noqa: E731
    x = torch.nn.functional.pad(as_common(x).reshape(-1, 1, n), (k - 1, k - 1))
    x_re, x_im = parts(x)
    k_re, k_im = parts(as_common(ker).flip(0).reshape(1, 1, k))
    conv = torch.nn.functional.conv1d
    out_re = conv(x_re, k_re)
    if is_complex:
        out_im = torch.zeros_like(out_re)
        if x_im is not None:
            out_im = out_im + conv(x_im, k_re)
        if k_im is not None:
            out_im = out_im + conv(x_re, k_im)
        if x_im is not None and k_im is not None:
            out_re = out_re - conv(x_im, k_im)
        out = torch.complex(out_re, out_im)
    else:
        out = out_re

    if padding == "valid":
        out = out[..., k - 1:n]
    elif padding == "same":
        start = (k - 1) // 2
        out = out[..., start:start + n]
    return out.reshape(*batch_shape, out.shape[-1]).movedim(-1, axis)


def _complex(tensor: Tensor) -> Tensor:
    if tensor.is_complex():
        return tensor
    return tensor.to(torch.complex128 if tensor.dtype == torch.float64 else torch.complex64)


def fft(tensor: Tensor, axis: int = -1) -> Tensor:
    """The unitary DFT along `axis`: `X_m = N^-1/2 sum_n x_n exp(-j 2 pi m n / N)`."""
    return torch.fft.fft(_complex(tensor), dim=axis, norm="ortho")


def ifft(tensor: Tensor, axis: int = -1) -> Tensor:
    """The unitary inverse DFT along `axis`."""
    return torch.fft.ifft(_complex(tensor), dim=axis, norm="ortho")


def empirical_psd(x: Tensor, oversampling: float = 1.0) -> tuple[Tensor, Tensor]:
    """The empirical power spectral density of `x` along its last axis.

    The mean of `|fft(x)|^2` over all other axes, centred on zero frequency.
    Returns `(freqs, psd)`, with the frequencies normalised to the symbol
    rate, spanning `[-oversampling / 2, oversampling / 2]`.
    """
    psd = fft(x).abs() ** 2
    if psd.dim() > 1:
        psd = psd.mean(dim=tuple(range(psd.dim() - 1)))
    psd = torch.fft.fftshift(psd, dim=-1)
    freqs = torch.linspace(-0.5 * oversampling, 0.5 * oversampling, psd.shape[0],
                           dtype=psd.dtype, device=psd.device)
    return freqs, psd


def empirical_aclr(x: Tensor, oversampling: float = 1.0, f_min: float = -0.5,
                   f_max: float = 0.5) -> Tensor:
    """The empirical adjacent channel leakage ratio of `x`.

    The power outside the band `(f_min, f_max)` over the power inside it,
    from `empirical_psd`. Bins exactly on a band edge count as neither.
    """
    if oversampling <= 0:
        raise ValueError(f"oversampling must be positive, got {oversampling}")
    if f_min >= f_max:
        raise ValueError(f"f_min ({f_min}) must be smaller than f_max ({f_max})")
    lowest, highest = -0.5 * oversampling, 0.5 * oversampling
    if f_min >= highest or f_max <= lowest:
        raise ValueError(f"the in-band ({f_min}, {f_max}) lies outside the spectrum "
                         f"[{lowest}, {highest}] for oversampling={oversampling}")
    num_bins = x.shape[-1]
    if num_bins == 1:
        has_bin = f_min < lowest < f_max
    else:
        spacing = oversampling / (num_bins - 1)
        first = 0 if f_min < lowest else math.floor((f_min - lowest) / spacing) + 1
        has_bin = first < num_bins and lowest + first * spacing < f_max
    if not has_bin:
        raise ValueError(f"the in-band ({f_min}, {f_max}) contains no bin of the "
                         f"{num_bins}-point spectrum")

    freqs, psd = empirical_psd(x, oversampling)
    zero = torch.zeros((), dtype=psd.dtype, device=psd.device)
    p_out = torch.where((freqs < f_min) | (freqs > f_max), psd, zero).sum()
    p_in = torch.where((freqs > f_min) & (freqs < f_max), psd, zero).sum()
    return p_out / p_in

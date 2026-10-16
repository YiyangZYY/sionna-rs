"""Channel utility functions: subcarrier frequencies, CIR-to-OFDM and CIR-to-time conversions.

Follows `subcarrier_frequencies`, `time_frequency_vector`,
`time_lag_discrete_time_channel`, `cir_to_ofdm_channel`, `cir_to_time_channel`
and `_toeplitz` in Sionna 2.2.1's `sionna/phy/channel/utils.py` (kind a, plain
PyTorch).
"""

import math

import torch
from torch import Tensor

__all__ = [
    "subcarrier_frequencies",
    "time_frequency_vector",
    "time_lag_discrete_time_channel",
    "cir_to_ofdm_channel",
    "cir_to_time_channel",
]


def subcarrier_frequencies(
    num_subcarriers: int,
    subcarrier_spacing: float,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """Baseband frequencies `[num_subcarriers]` spaced by `subcarrier_spacing` [Hz].

    Even `N`: `[-N/2, ..., 0, ..., N/2 - 1] * df`.
    Odd `N`: `[-(N-1)/2, ..., 0, ..., (N-1)/2] * df`.
    """
    start = -(num_subcarriers // 2)
    limit = num_subcarriers // 2 if num_subcarriers % 2 == 0 else num_subcarriers // 2 + 1
    return torch.arange(start, limit, dtype=dtype, device=device) * float(subcarrier_spacing)


def time_frequency_vector(
    num_samples: int,
    sample_duration: float,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> tuple[Tensor, Tensor]:
    """Time and frequency vectors `(t, f)` of length `num_samples`."""
    n = int(num_samples)
    if n % 2 == 0:
        n_min, n_max = -n // 2, n // 2 - 1
    else:
        n_min, n_max = -(n - 1) // 2, (n + 1) // 2 - 1
    idx = torch.linspace(n_min, n_max, n, dtype=dtype, device=device)
    t = idx * float(sample_duration)
    f = idx * (1.0 / (float(sample_duration) * n))
    return t, f


def time_lag_discrete_time_channel(
    bandwidth: float,
    maximum_delay_spread: float = 3e-6,
) -> tuple[int, int]:
    """Recommended `(l_min, l_max)` tap lags for a discrete baseband channel."""
    l_min = -6
    l_max = int(math.ceil(float(maximum_delay_spread) * float(bandwidth)) + 6)
    return l_min, l_max


def _expand_tau(tau: Tensor, a: Tensor) -> Tensor:
    if tau.dim() == 4:
        return tau.unsqueeze(2).unsqueeze(4)
    return tau


def cir_to_ofdm_channel(
    frequencies: Tensor,
    a: Tensor,
    tau: Tensor,
    normalize: bool = False,
) -> Tensor:
    """Evaluates `H(f) = sum_m a_m exp(-j 2 pi f tau_m)` at `frequencies`.

    :param frequencies: `[fft_size]` subcarrier frequencies [Hz].
    :param a: `[batch, num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, num_time_steps]` complex.
    :param tau: `[batch, num_rx, num_tx, num_paths]` or
        `[batch, num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths]` real [s].
    :param normalize: normalize to unit average energy per resource element.
    :return: `[batch, num_rx, num_rx_ant, num_tx, num_tx_ant, num_time_steps, fft_size]` complex.
    """
    tau_exp = _expand_tau(tau, a).unsqueeze(-1)
    freqs = frequencies.to(device=tau.device, dtype=tau.dtype)
    phase = (-2.0 * math.pi) * freqs * tau_exp
    e = torch.exp(torch.complex(torch.zeros_like(phase), phase)).to(a.dtype)
    # Broadcast size-1 antenna dims in `e` against `a` without materializing [..., P, T, F].
    e = e.expand(*a.shape[:6], freqs.shape[0])
    h_f = torch.einsum("...pt,...pf->...tf", a, e)

    if normalize:
        c = h_f.abs().square().mean(dim=(2, 4, 5, 6), keepdim=True).sqrt()
        h_f = torch.where(c > 0, h_f / c, h_f)
    return h_f


def cir_to_time_channel(
    bandwidth: float,
    a: Tensor,
    tau: Tensor,
    l_min: int,
    l_max: int,
    normalize: bool = False,
) -> Tensor:
    """Computes sinc-filtered discrete-time channel taps from CIR `(a, tau)`.

    `h[b, l] = sum_m a_m(b/W) * sinc(l - W * tau_m)` for `l in [l_min, l_max]`.

    :param bandwidth: channel bandwidth `W` [Hz].
    :param a: `[batch, num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, num_time_steps]` complex.
    :param tau: `[batch, num_rx, num_tx, num_paths]` or 6D path delays [s].
    :param l_min, l_max: smallest and largest discrete time lags (inclusive).
    :param normalize: normalize to unit average energy per time step.
    :return: `[batch, num_rx, num_rx_ant, num_tx, num_tx_ant, num_time_steps, l_max - l_min + 1]`.
    """
    tau_exp = _expand_tau(tau, a).unsqueeze(-1)
    lags = torch.arange(l_min, l_max + 1, dtype=tau.dtype, device=tau.device)
    g = torch.sinc(lags - tau_exp * float(bandwidth)).to(a.dtype)
    g = g.expand(*a.shape[:6], lags.shape[0])
    hm = torch.einsum("...pt,...pl->...tl", a, g)

    if normalize:
        c = hm.abs().square().sum(dim=6, keepdim=True).mean(dim=(2, 4, 5), keepdim=True).sqrt()
        hm = torch.where(c > 0, hm / c, hm)
    return hm


def _toeplitz(col: Tensor, row: Tensor) -> Tensor:
    """Constructs a Toeplitz matrix `[..., n, m]` from first column `col` and first row `row`."""
    n, m = col.shape[-1], row.shape[-1]
    vals = torch.cat([row[..., 1:].flip(dims=[-1]), col], dim=-1)
    i_idx = torch.arange(n, device=col.device).unsqueeze(1)
    j_idx = torch.arange(m, device=col.device).unsqueeze(0)
    indices = (m - 1) - j_idx + i_idx
    batch_shape = col.shape[:-1]
    for _ in batch_shape:
        indices = indices.unsqueeze(0)
    indices = indices.expand(*batch_shape, n, m)
    return torch.gather(vals.unsqueeze(-2).expand(*batch_shape, n, -1), -1, indices)

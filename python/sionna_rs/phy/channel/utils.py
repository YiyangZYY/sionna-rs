"""Channel utility functions: frequency grids, channel-domain conversions, angles
and spatial correlation matrices.

Follows `sionna/phy/channel/utils.py` in Sionna 2.2.1 (kind a, plain PyTorch).
The topology helpers from the same Sionna file are in `topology.py`.
"""

import math
import warnings

import torch
from torch import Tensor

from sionna_rs.phy.channel.constants import DEFAULT_L_MIN
from sionna_rs.phy.channel.topology import (
    random_ut_properties,
    set_3gpp_scenario_parameters,
)

__all__ = [
    "subcarrier_frequencies",
    "time_frequency_vector",
    "time_lag_discrete_time_channel",
    "cir_to_ofdm_channel",
    "cir_to_time_channel",
    "time_to_ofdm_channel",
    "ofdm_to_time_channel",
    "time_to_doppler_channel",
    "ofdm_to_delay_doppler_channel",
    "deg_2_rad",
    "rad_2_deg",
    "wrap_angle_0_360",
    "set_3gpp_scenario_parameters",
    "random_ut_properties",
    "exp_corr_mat",
    "one_ring_corr_mat",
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
    l_min = DEFAULT_L_MIN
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


def time_to_ofdm_channel(h_t: Tensor, rg, l_min: int) -> Tensor:
    """Frequency response `[..., num_ofdm_symbols, fft_size]` from discrete taps.

    `h[b, n] = sum_l h_t[b, l] exp(-j 2 pi n l / N)`, taken once per OFDM symbol
    (the first sample after the cyclic prefix), with the zero subcarrier centred.

    :param h_t: `[..., num_time_steps, l_max - l_min + 1]` taps.
    :param rg: the `ResourceGrid`.
    :param l_min: smallest time lag of `h_t`.
    """
    ofdm_length = rg.fft_size + rg.cyclic_prefix_length
    h_t = h_t[..., rg.cyclic_prefix_length : rg.num_time_samples : ofdm_length, :]
    pad = rg.fft_size - h_t.shape[-1]
    if pad < 0:
        raise ValueError(f"h_t has {h_t.shape[-1]} lags, more than fft_size ({rg.fft_size})")
    h_t = torch.nn.functional.pad(h_t, (0, pad))
    # Lag l sits at index l mod N.
    h_t = torch.roll(h_t, shifts=l_min, dims=-1)
    return torch.fft.fftshift(torch.fft.fft(h_t), dim=-1)


def ofdm_to_time_channel(h_f: Tensor, l_min: int = 0, l_max: int | None = None) -> Tensor:
    """Taps `[..., num_time_steps, num_lags]` for lags `l_min..l_max` from a full OFDM grid.

    `h_t[b, l] = (1/N) sum_n h_f[b, n] exp(j 2 pi n l / N)`, the inverse of
    `time_to_ofdm_channel` (without its downsampling). `h_f` must be a complete
    grid in centred subcarrier order. `l_max=None` returns all `N` lags.
    """
    fft_size = h_f.shape[-1]
    if not -fft_size < l_min < fft_size:
        raise ValueError(f"l_min ({l_min}) must satisfy -fft_size < l_min < fft_size ({fft_size})")
    if l_max is None:
        num_lags = fft_size
    else:
        if l_max < l_min:
            raise ValueError(f"l_max ({l_max}) must be >= l_min ({l_min})")
        num_lags = l_max - l_min + 1
        if num_lags > fft_size:
            raise ValueError(f"{num_lags} lags requested, more than fft_size ({fft_size})")
    h_t = torch.fft.ifft(torch.fft.ifftshift(h_f, dim=-1), dim=-1)
    return torch.roll(h_t, shifts=-l_min, dims=-1)[..., :num_lags]


def time_to_doppler_channel(h_t: Tensor) -> Tensor:
    """Delay-Doppler channel `[..., num_doppler_bins, num_lags]` from `[..., num_time_steps, num_lags]`.

    `h_dd[q, l] = (1/S) sum_b h_t[b, l] exp(-j 2 pi b q / S)`, zero Doppler centred.
    """
    return torch.fft.fftshift(torch.fft.fft(h_t, dim=-2, norm="forward"), dim=-2)


def ofdm_to_delay_doppler_channel(h_f: Tensor, l_min: int = 0, l_max: int | None = None) -> Tensor:
    """`time_to_doppler_channel(ofdm_to_time_channel(h_f, l_min, l_max))`."""
    return time_to_doppler_channel(ofdm_to_time_channel(h_f, l_min, l_max))


def deg_2_rad(x: Tensor) -> Tensor:
    return x * (math.pi / 180.0)


def rad_2_deg(x: Tensor) -> Tensor:
    return x * (180.0 / math.pi)


def wrap_angle_0_360(angle: Tensor) -> Tensor:
    return angle % 360.0


def exp_corr_mat(
    a,
    n: int,
    dtype: torch.dtype = torch.complex64,
    device: torch.device | str | None = None,
) -> Tensor:
    """Exponential correlation matrices `[..., n, n]` with `R[i, j] = a^(i-j)` for `i >= j`.

    The upper triangle is the conjugate: `R[i, j] = conj(a)^(j-i)`.

    :param a: `|a| < 1`, scalar or tensor of any shape `[...]`.
    """
    a = torch.as_tensor(a, dtype=dtype, device=device).unsqueeze(-1)
    if not bool((a.abs() < 1).all()):
        raise ValueError("every |a| must be smaller than one")
    exp = torch.arange(n, device=a.device).to(dtype)
    col = torch.pow(a, exp)
    # 0 ** 0 gives nan for complex tensors; it should be 1.
    col = torch.where(torch.isnan(col.real), torch.ones_like(col), col)
    return _toeplitz(col, col.conj())


def one_ring_corr_mat(
    phi_deg,
    num_ant: int,
    d_h: float = 0.5,
    sigma_phi_deg: float = 15.0,
    dtype: torch.dtype = torch.complex64,
    device: torch.device | str | None = None,
) -> Tensor:
    """One-ring correlation matrices `[..., num_ant, num_ant]` of a uniform linear array.

    `R[i, j] = exp(j 2 pi d_h (i-j) sin phi) exp(-(sigma_phi 2 pi d_h (i-j) cos phi)^2 / 2)`
    (lower triangle; the upper one is its conjugate).

    :param phi_deg: arrival angle(s) [deg], any shape `[...]`.
    :param d_h: antenna spacing [wavelengths].
    :param sigma_phi_deg: angular spread [deg], should be at most 15.
    """
    if sigma_phi_deg > 15:
        warnings.warn("sigma_phi_deg should be smaller than 15.", UserWarning, stacklevel=2)
    real = dtype.to_real()
    phi = deg_2_rad(torch.as_tensor(phi_deg, dtype=real, device=device))
    phi = phi.unsqueeze(-1)
    sigma_phi = math.radians(sigma_phi_deg)
    d = 2.0 * math.pi * d_h * torch.arange(num_ant, dtype=real, device=phi.device)
    exp_a = torch.polar(torch.ones_like(d * phi), d * torch.sin(phi))
    exp_b = torch.exp(-0.5 * (sigma_phi * d * torch.cos(phi)) ** 2)
    col = (exp_a * exp_b).to(dtype)
    return _toeplitz(col, col.conj())

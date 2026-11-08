"""Plots of sensing spectra: delay-Doppler maps and angular scans.

Follows `sionna/phy/isac/plotting.py` in Sionna 2.2.1 (kind py). Needs
matplotlib (the `plot` extra), imported when a plot is drawn.

Powers are shown in linear scale or in dB, optionally normalised to their
maximum, and floored at `db_floor` dB. Delay-Doppler axes are bin indices,
or with the sample rates delays [us] and Doppler shifts [kHz], or with the
wavelength too ranges `c tau / 2` [m] and radial velocities `lambda f_D / 2`
[m/s]; Doppler bin 0 is in the middle (an `fftshift`ed spectrum).
"""

import math
import numbers

import numpy as np
import torch
from torch import Tensor

from sionna_rs.phy.constants import SPEED_OF_LIGHT

__all__ = ["plot_delay_doppler", "plot_angular_scan"]


def plot_delay_doppler(delay_doppler_spectrum: Tensor, *, l_min: int = 0,
                       fast_time_sample_rate: float | None = None,
                       slow_time_sample_rate: float | None = None,
                       wavelength: float | None = None, domain: str = "auto",
                       scale: str = "db", normalize: bool = True, db_floor: float = -40.0,
                       ax=None, cmap: str = "viridis"):
    """Plot a `[num_doppler_bins, num_delay_bins]` power spectrum whose first
    delay bin is `l_min`. Returns `(figure, axes)`.

    :param domain: `"index"`, `"delay_doppler"`, `"range_velocity"`, or
        `"auto"` (physical axes when the sample rates are given).
    """
    import matplotlib.pyplot as plt
    spectrum = _check_spectrum(delay_doppler_spectrum, "delay_doppler_spectrum")
    _one_of(domain, ("auto", "index", "delay_doppler", "range_velocity"), "domain")
    _one_of(scale, ("linear", "db"), "scale")
    if not isinstance(l_min, numbers.Integral):
        raise TypeError("`l_min` must be an integer.")
    if (fast_time_sample_rate is None) != (slow_time_sample_rate is None):
        raise ValueError("`fast_time_sample_rate` and `slow_time_sample_rate` must either both "
                         "be provided or both be omitted.")
    have_rates = fast_time_sample_rate is not None
    if have_rates:
        fast_time_sample_rate = _positive(fast_time_sample_rate, "fast_time_sample_rate")
        slow_time_sample_rate = _positive(slow_time_sample_rate, "slow_time_sample_rate")
    if domain == "auto":
        domain = "delay_doppler" if have_rates else "index"
    if domain in ("delay_doppler", "range_velocity") and not have_rates:
        raise ValueError("Physical axes require `fast_time_sample_rate` and "
                         "`slow_time_sample_rate`.")
    if domain == "range_velocity":
        if wavelength is None:
            raise ValueError("`wavelength` is required for range-velocity axes.")
        wavelength = _positive(wavelength, "wavelength")
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    else:
        fig = ax.figure

    # Bin edges, centred on the bins.
    num_doppler, num_delay = spectrum.shape
    delay = np.arange(l_min, l_min + num_delay + 1, dtype=np.float64) - 0.5
    doppler = np.arange(num_doppler + 1, dtype=np.float64) - num_doppler // 2 - 0.5
    title = "Delay-Doppler Spectrum"
    if domain == "index":
        xlabel, ylabel = "Delay-bin index", "Doppler-bin index"
    else:
        delay /= fast_time_sample_rate
        doppler *= slow_time_sample_rate / num_doppler
        if domain == "delay_doppler":
            delay *= 1e6
            doppler /= 1e3
            xlabel, ylabel = "Delay [$\\mu$s]", "Doppler frequency [kHz]"
        else:
            delay *= SPEED_OF_LIGHT / 2
            doppler *= wavelength / 2
            xlabel, ylabel = "Range [m]", "Radial velocity [m/s]"
            title = "Range-Velocity Spectrum"
    values, label, vmin, vmax = _display_values(spectrum, scale, normalize, db_floor)
    image = ax.pcolormesh(delay, doppler, values, shading="flat", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    fig.colorbar(image, ax=ax, label=label)
    return fig, ax


def plot_angular_scan(angular_spectrum: Tensor, theta: Tensor, phi: Tensor, *,
                      display_unit: str = "deg", scale: str = "db", normalize: bool = True,
                      db_floor: float = -40.0, ax=None, cmap: str = "viridis"):
    """Plot a `[num_theta, num_phi]` power spectrum over zenith `theta` and
    azimuth `phi` [rad]: a map, or a profile when one of them has a single
    value. Returns `(figure, axes)`."""
    import matplotlib.pyplot as plt
    spectrum = _check_spectrum(angular_spectrum, "angular_spectrum")
    for value, name in ((theta, "theta"), (phi, "phi")):
        if not isinstance(value, Tensor):
            raise TypeError(f"`{name}` must be a torch.Tensor.")
    if theta.dim() != 1 or theta.shape[0] != spectrum.shape[0]:
        raise ValueError(f"`theta` must have length {spectrum.shape[0]}.")
    if phi.dim() != 1 or phi.shape[0] != spectrum.shape[1]:
        raise ValueError(f"`phi` must have length {spectrum.shape[1]}.")
    _one_of(display_unit, ("rad", "deg"), "display_unit")
    _one_of(scale, ("linear", "db"), "scale")
    theta, phi = theta.detach().cpu().numpy(), phi.detach().cpu().numpy()
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    else:
        fig = ax.figure
    if display_unit == "deg":
        theta, phi = np.rad2deg(theta), np.rad2deg(phi)
    unit = display_unit

    values, label, vmin, vmax = _display_values(spectrum, scale, normalize, db_floor)
    num_theta, num_phi = spectrum.shape
    if num_theta == 1 or num_phi == 1:
        if num_theta == 1:
            coordinate, profile = phi, values[0]
            xlabel = f"Azimuth $\\varphi$ [{unit}]"
        else:
            coordinate, profile = theta, values[:, 0]
            xlabel = f"Zenith $\\theta$ [{unit}]"
        ax.plot(coordinate, profile, marker="o", markersize=3)
        ax.set(xlabel=xlabel, ylabel=label, title="Angular Spectrum")
        ax.grid()
    else:
        image = ax.pcolormesh(phi, theta, values, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set(xlabel=f"Azimuth $\\varphi$ [{unit}]", ylabel=f"Zenith $\\theta$ [{unit}]",
               title="Angular Spectrum")
        fig.colorbar(image, ax=ax, label=label)
    return fig, ax


def _one_of(value, options, name: str) -> None:
    if value not in options:
        raise ValueError(f"`{name}` must be one of {options}, got {value!r}.")


def _positive(value, name: str) -> float:
    if isinstance(value, Tensor) and value.numel() == 1 and not value.is_complex():
        value = value.item()
    if not isinstance(value, numbers.Real):
        raise TypeError(f"`{name}` must be a real number.")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"`{name}` must be finite and strictly positive.")
    return value


def _check_spectrum(spectrum: Tensor, name: str) -> Tensor:
    if not isinstance(spectrum, Tensor):
        raise TypeError(f"`{name}` must be a torch.Tensor.")
    if spectrum.dim() != 2:
        raise ValueError(f"`{name}` must have rank two.")
    if spectrum.is_complex():
        raise TypeError(f"`{name}` must be real-valued.")
    spectrum = spectrum.detach()
    if not bool((torch.isfinite(spectrum) & (spectrum >= 0)).all()):
        raise ValueError(f"`{name}` must contain finite, non-negative powers.")
    return spectrum


def _display_values(spectrum: Tensor, scale: str, normalize: bool, db_floor: float):
    """`(values, colorbar label, vmin, vmax)` of the spectrum as drawn."""
    values = spectrum.to(torch.float64)
    maximum = float(values.max())
    normalized = normalize and maximum > 0
    if normalized:
        values = values / maximum
    if scale == "linear":
        label = "Normalized power" if normalized else "Power"
        return values.cpu().numpy(), label, 0.0, 1.0 if normalized else None
    if maximum == 0:
        values = torch.full_like(values, db_floor)
    else:
        tiny = torch.finfo(values.dtype).tiny
        values = (10 * torch.log10(values.clamp(min=tiny))).clamp(min=db_floor)
    label = "Normalized power [dB]" if normalized else "Power [dB]"
    return values.cpu().numpy(), label, db_floor, 0.0 if normalized else None

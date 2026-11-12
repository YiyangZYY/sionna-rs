"""Pulse-shaping filters: raised cosine, root raised cosine, sinc and custom.

Follows `sionna/phy/signal/filter.py` in Sionna 2.2.1 (kind a, plain PyTorch).
A filter samples its impulse response `samples_per_symbol` times per symbol
over `span_in_symbols` symbols (always an odd number of taps, centred on
zero), optionally applies a window, optionally normalises to unit energy, and
convolves its input with the result.

The taps are computed in float64 with NumPy, as in Sionna, then cast. `show`
(plotting) is not ported.
"""

import numpy as np
import torch
from torch import Tensor, nn

from sionna_rs.phy.signal.utils import convolve, empirical_aclr
from sionna_rs.phy.signal.window import BlackmanWindow, HammingWindow, HannWindow, Window

__all__ = ["Filter", "RaisedCosineFilter", "RootRaisedCosineFilter", "SincFilter",
           "CustomFilter"]

_WINDOWS = {"hann": HannWindow, "hamming": HammingWindow, "blackman": BlackmanWindow}


class Filter(nn.Module):
    """Base class: holds the taps and filters an input with them.

    :param span_in_symbols: filter span, in symbols.
    :param samples_per_symbol: oversampling factor.
    :param window: a `Window`, `"hann"`, `"hamming"`, `"blackman"` or `None`.
    :param normalize: scale the (windowed) taps to unit energy.
    :param dtype: real dtype of the taps.
    """

    def __init__(self, span_in_symbols: int, samples_per_symbol: int, window=None,
                 normalize: bool = True, dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None):
        super().__init__()
        if span_in_symbols <= 0:
            raise ValueError(f"span_in_symbols must be positive, got {span_in_symbols}")
        if samples_per_symbol <= 0:
            raise ValueError(f"samples_per_symbol must be positive, got {samples_per_symbol}")
        if not isinstance(normalize, bool):
            raise ValueError(f"normalize must be bool, got {type(normalize)}")
        self._span_in_symbols = span_in_symbols
        self.samples_per_symbol = samples_per_symbol
        self.normalize = normalize
        self._dtype = dtype
        self._device = device
        self._coefficients = None
        self.set_window(window)

    @property
    def span_in_symbols(self) -> int:
        return self._span_in_symbols

    @property
    def length(self) -> int:
        """The number of taps: the span in samples, rounded up to an odd number."""
        return 2 * (self._span_in_symbols * self.samples_per_symbol // 2) + 1

    @property
    def window(self) -> Window | None:
        return self._window

    def set_window(self, value) -> None:
        """Set the window: a `Window`, `"hann"`, `"hamming"`, `"blackman"` or `None`.

        A method rather than a property setter, since `nn.Module` would
        register a `Window` as a submodule without calling the setter.
        """
        if isinstance(value, str):
            if value not in _WINDOWS:
                raise ValueError(f"window must be 'hann', 'hamming' or 'blackman', got {value!r}")
            value = _WINDOWS[value](dtype=self._dtype, device=self._device)
        elif value is not None and not isinstance(value, Window):
            raise ValueError("window must be a Window, 'hann', 'hamming', 'blackman' or None, "
                             f"got {type(value)}")
        if value is not None:
            if value._dtype != self._dtype:
                raise ValueError("the window and the filter must have the same dtype, "
                                 f"got {value._dtype} and {self._dtype}")
            value(torch.ones(self.length, dtype=self._dtype, device=self._device))  # Fix its length.
        self._window = value

    @property
    def coefficients(self) -> Tensor:
        """The raw taps `[length]`, before windowing and normalisation."""
        return self._coefficients

    @coefficients.setter
    def coefficients(self, value) -> None:
        value = torch.as_tensor(value, device=self._device)
        cdtype = torch.complex128 if self._dtype == torch.float64 else torch.complex64
        value = value.to(cdtype if value.is_complex() else self._dtype)
        if self.window is not None and value.shape[-1] != self.window.length:
            raise ValueError(f"cannot set {value.shape[-1]} taps under a window of length "
                             f"{self.window.length}; set_window(None) first")
        self._coefficients = value

    @property
    def sampling_times(self) -> np.ndarray:
        """The tap times, in symbol periods, centred on zero."""
        n_min = -(self.length // 2)
        return np.arange(n_min, n_min + self.length, dtype=np.float32) / self.samples_per_symbol

    def _taps(self) -> Tensor:
        """The taps actually used: windowed, then normalised."""
        h = self.coefficients
        if self.window is not None:
            h = self.window(h)
        if self.normalize:
            h = h / torch.sqrt(torch.sum(h.abs() ** 2))
        return h

    @property
    def aclr(self) -> Tensor:
        """The filter's adjacent channel leakage ratio, from a zero-padded spectrum."""
        h = self._taps()
        fft_size = max(1024, h.shape[-1])
        h = torch.cat([h, torch.zeros(fft_size - h.shape[-1], dtype=h.dtype, device=h.device)])
        return empirical_aclr(h, oversampling=self.samples_per_symbol)

    def forward(self, x: Tensor, padding: str = "full", conjugate: bool = False) -> Tensor:
        """Filter `x` along its last axis; see `convolve` for `padding`.

        `conjugate` filters with the conjugate taps, as a matched filter does.
        """
        h = self._taps()
        if conjugate and h.is_complex():
            h = h.conj()
        return convolve(x, h.to(x.device), padding=padding)

    def show(self, response: str = "impulse", scale: str = "lin"):
        """Plot the impulse or magnitude response of the filter."""
        import matplotlib.pyplot as plt

        if response not in ("impulse", "magnitude"):
            raise ValueError(f"response must be 'impulse' or 'magnitude', got {response!r}")
        h = self._taps()
        h_np = h.detach().cpu().numpy()
        fig = plt.figure(figsize=(12, 6))
        ax = fig.add_subplot(111)
        if response == "impulse":
            t = self.sampling_times
            ax.plot(t, np.real(h_np))
            if h.is_complex():
                ax.plot(t, np.imag(h_np))
                ax.legend(["Real part", "Imaginary part"])
            ax.set_title("Impulse response")
            ax.grid()
            ax.set_xlabel(r"Normalized time $(t/T)$")
            ax.set_ylabel(r"$h(t)$")
            ax.set_xlim(float(t[0]), float(t[-1]))
        else:
            if scale not in ("lin", "db"):
                raise ValueError(f"scale must be 'lin' or 'db', got {scale!r}")
            fft_size = max(1024, h.shape[-1])
            h_fft = np.abs(np.fft.fftshift(np.fft.fft(h_np, fft_size)))
            if scale == "db":
                h_fft = 10.0 * np.log10(np.maximum(h_fft, 1e-10))
                ax.set_ylabel(r"$|H(f)|$ (dB)")
            else:
                ax.set_ylabel(r"$|H(f)|$")
            f = np.linspace(-self.samples_per_symbol / 2, self.samples_per_symbol / 2, fft_size)
            ax.plot(f, h_fft)
            ax.set_title("Magnitude response")
            ax.grid()
            ax.set_xlabel(r"Normalized frequency $(f/W)$")
            ax.set_xlim(float(f[0]), float(f[-1]))
        return fig


def _check_beta(beta: float) -> None:
    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"beta must be in [0, 1], got {beta}")


def _close(t: float, edge: float) -> bool:
    """Whether `t` sits on a removable singularity at `edge`, as Sionna tests it."""
    return bool(np.isclose(t, edge, rtol=np.finfo(np.float32).eps, atol=0))


class RaisedCosineFilter(Filter):
    """The raised-cosine pulse with roll-off `beta` in `[0, 1]`.

    `h(t) = sinc(t) cos(pi beta t) / (1 - (2 beta t)^2)`, with its limit
    `pi / 4 sinc(1 / (2 beta))` at `|t| = 1 / (2 beta)`.
    """

    def __init__(self, span_in_symbols: int, samples_per_symbol: int, beta: float,
                 window=None, normalize: bool = True, dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None):
        super().__init__(span_in_symbols, samples_per_symbol, window, normalize, dtype, device)
        _check_beta(beta)
        self.beta = beta
        h = []
        for t in np.abs(np.asarray(self.sampling_times, np.float64)):
            if beta > 0 and _close(t, 1.0 / (2.0 * beta)):
                h.append(np.pi / 4.0 * np.sinc(1.0 / (2.0 * beta)))
            else:
                h.append(np.sinc(t) * np.cos(np.pi * beta * t) / (1.0 - (2.0 * beta * t) ** 2))
        self.coefficients = np.array(h)


class RootRaisedCosineFilter(Filter):
    """The root-raised-cosine pulse with roll-off `beta` in `[0, 1]`.

    Two of them in cascade make a raised cosine. The formula has removable
    singularities at `t = 0` and `|t| = 1 / (4 beta)`, filled by their limits.
    """

    def __init__(self, span_in_symbols: int, samples_per_symbol: int, beta: float,
                 window=None, normalize: bool = True, dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None):
        super().__init__(span_in_symbols, samples_per_symbol, window, normalize, dtype, device)
        _check_beta(beta)
        self.beta = beta
        h = []
        for t in np.abs(np.asarray(self.sampling_times, np.float64)):
            if t == 0:
                h.append(1.0 + beta * (4.0 / np.pi - 1.0))
            elif beta > 0 and _close(t, 1.0 / (4.0 * beta)):
                h.append(beta / np.sqrt(2.0) * ((1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
                                                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))))
            else:
                h.append((np.sin(np.pi * t * (1.0 - beta))
                          + 4.0 * beta * t * np.cos(np.pi * t * (1.0 + beta)))
                         / (np.pi * t * (1.0 - (4.0 * beta * t) ** 2)))
        self.coefficients = np.array(h)


class SincFilter(Filter):
    """The ideal low-pass pulse, `h(t) = sinc(t)`."""

    def __init__(self, span_in_symbols: int, samples_per_symbol: int, window=None,
                 normalize: bool = True, dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None):
        super().__init__(span_in_symbols, samples_per_symbol, window, normalize, dtype, device)
        # In float32, as Sionna computes it (the zeros come out near 3e-8).
        self.coefficients = np.sinc(self.sampling_times)


class CustomFilter(Filter):
    """A filter with given taps `[length]` (an odd number, real or complex)."""

    def __init__(self, samples_per_symbol: int, coefficients, window=None,
                 normalize: bool = True, dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None):
        if samples_per_symbol <= 0:
            raise ValueError(f"samples_per_symbol must be positive, got {samples_per_symbol}")
        num_taps = int(torch.as_tensor(coefficients).shape[-1])
        if num_taps % 2 != 1:
            raise ValueError(f"the number of coefficients must be odd, got {num_taps}")
        self._num_taps = num_taps
        super().__init__(max(1, num_taps // samples_per_symbol), samples_per_symbol, window,
                         normalize, dtype, device)
        self.coefficients = coefficients

    @property
    def span_in_symbols(self) -> int:
        return max(1, self.length // self.samples_per_symbol)

    @property
    def length(self) -> int:
        return self._num_taps if self._coefficients is None else self._coefficients.shape[-1]

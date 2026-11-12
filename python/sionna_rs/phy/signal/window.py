"""Window functions applied along the last axis.

Follows `sionna/phy/signal/window.py` in Sionna 2.2.1 (kind a, plain PyTorch).
The Hann, Hamming and Blackman windows take their length from the first input
they see and keep it; a later input of another length is an error, as in
Sionna. With `normalize`, the window is scaled to unit average energy.
"""

import math

import numpy as np
import torch
from torch import Tensor, nn

__all__ = ["Window", "CustomWindow", "HannWindow", "HammingWindow", "BlackmanWindow"]


class Window(nn.Module):
    """Multiplies the last axis of its input by a real window.

    :param normalize: scale the window to unit average energy, `mean(w^2) = 1`.
    :param dtype: real dtype of the coefficients.
    """

    def __init__(self, normalize: bool = False, dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None):
        super().__init__()
        if not isinstance(normalize, bool):
            raise ValueError(f"normalize must be bool, got {type(normalize)}")
        self.normalize = normalize
        self._dtype = dtype
        self._device = device
        self._coefficients = None

    @property
    def coefficients(self) -> Tensor | None:
        """The window `[length]`, or `None` until a length is known."""
        return self._coefficients

    @coefficients.setter
    def coefficients(self, value) -> None:
        self._coefficients = torch.as_tensor(value, dtype=self._dtype, device=self._device)

    @property
    def length(self) -> int:
        return self.coefficients.shape[0]

    def _window_for(self, length: int) -> np.ndarray:
        """The window of `length` samples, for windows defined by a formula."""
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        if self.coefficients is None:
            self.coefficients = self._window_for(x.shape[-1])
        w = self.coefficients
        if x.shape[-1] != w.shape[-1]:
            raise ValueError(f"the input length ({x.shape[-1]}) must match the window "
                             f"length ({w.shape[-1]})")
        if self.normalize:
            w = w / torch.sqrt(torch.mean(w**2))
        return w.to(x.device) * x

    def show(self, samples_per_symbol: int, domain: str = "time", scale: str = "lin"):
        """Plot the window in the time or frequency domain."""
        import matplotlib.pyplot as plt

        if domain not in ("time", "frequency"):
            raise ValueError(f"domain must be 'time' or 'frequency', got {domain!r}")
        if self.coefficients is None:
            raise ValueError("Window coefficients are not initialized yet.")
        w = self.coefficients
        if self.normalize:
            w = w / torch.sqrt(torch.mean(w**2))
        w_np = w.detach().cpu().numpy()
        fig = plt.figure(figsize=(12, 6))
        ax = fig.add_subplot(111)
        if domain == "time":
            n_min = -(self.length // 2)
            t = np.arange(n_min, n_min + self.length, dtype=np.float32) / samples_per_symbol
            ax.plot(t, np.real(w_np))
            ax.set_title("Time domain")
            ax.grid()
            ax.set_xlabel(r"Normalized time $(t/T)$")
            ax.set_ylabel(r"$w(t)$")
            ax.set_xlim(float(t[0]), float(t[-1]))
        else:
            if scale not in ("lin", "db"):
                raise ValueError(f"scale must be 'lin' or 'db', got {scale!r}")
            fft_size = max(1024, w.shape[-1])
            h = np.abs(np.fft.fftshift(np.fft.fft(w_np, fft_size)))
            if scale == "db":
                h = 10.0 * np.log10(np.maximum(h, 1e-10))
                ax.set_ylabel(r"$|W(f)|$ (dB)")
            else:
                ax.set_ylabel(r"$|W(f)|$")
            f = np.linspace(-samples_per_symbol / 2, samples_per_symbol / 2, fft_size)
            ax.plot(f, h)
            ax.set_title("Frequency domain")
            ax.grid()
            ax.set_xlabel(r"Normalized frequency $(f/W)$")
            ax.set_xlim(float(f[0]), float(f[-1]))
        return fig


class CustomWindow(Window):
    """A window with given coefficients `[length]`."""

    def __init__(self, coefficients, normalize: bool = False,
                 dtype: torch.dtype = torch.float32, device: torch.device | str | None = None):
        super().__init__(normalize, dtype, device)
        self.coefficients = coefficients


class HannWindow(Window):
    """`w_n = sin^2(pi n / N)`."""

    def _window_for(self, length: int) -> np.ndarray:
        return np.sin(math.pi * np.arange(length) / length) ** 2


class HammingWindow(Window):
    """`w_n = a0 - (1 - a0) cos(2 pi n / N)`, with `a0 = 25/46`."""

    def _window_for(self, length: int) -> np.ndarray:
        a0 = 25.0 / 46.0
        return a0 - (1.0 - a0) * np.cos(2.0 * math.pi * np.arange(length) / length)


class BlackmanWindow(Window):
    """The exact Blackman window, `a0 - a1 cos(2 pi n / N) + a2 cos(4 pi n / N)`."""

    def _window_for(self, length: int) -> np.ndarray:
        a0, a1, a2 = 7938.0 / 18608.0, 9240.0 / 18608.0, 1430.0 / 18608.0
        n = np.arange(length)
        return a0 - a1 * np.cos(2.0 * math.pi * n / length) + a2 * np.cos(4.0 * math.pi * n / length)

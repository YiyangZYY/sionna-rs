"""Constellations: QAM, PAM, or any set of `2**num_bits_per_symbol` points.

Follows `pam_gray`, `qam`, `pam` and `Constellation` in Sionna 2.2.1's
`sionna/phy/mapping.py`, and 3GPP TS 38.211 section 5.1 for the Gray labelling.

The bit label of point `m` is `m` in binary, most significant bit first. The
mapper and the demapper rely on that order and nothing else.
"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn


def pam_gray(b: Sequence[int]) -> int:
    """The Gray-labelled PAM point of the bits `b`, in {±1, ±3, ..., ±(2^n - 1)}.

    The recursion of 38.211 section 5.1: the first bit picks the sign, the rest
    pick the distance from the edge.
    """
    if len(b) > 1:
        return (1 - 2 * b[0]) * (2 ** (len(b) - 1) - pam_gray(b[1:]))
    return 1 - 2 * b[0]


def _labels(num_bits: int) -> Tensor:
    """`[2**num_bits, num_bits]` bit labels, most significant bit first."""
    m = torch.arange(2**num_bits)[:, None]
    return (m >> torch.arange(num_bits - 1, -1, -1)) & 1


def _pam_gray_rows(bits: Tensor) -> Tensor:
    """`pam_gray` applied to each row of `bits` (`[..., n]`), unrolled from the
    last bit so that it runs on whole tensors."""
    n = bits.shape[-1]
    value = 1 - 2 * bits[..., -1]
    for j in range(n - 2, -1, -1):
        value = (1 - 2 * bits[..., j]) * (2 ** (n - 1 - j) - value)
    return value


def _unit_power(c: Tensor) -> Tensor:
    return c / c.abs().square().mean().sqrt()


def qam(num_bits_per_symbol: int, normalize: bool = True,
        dtype: torch.dtype = torch.complex64) -> Tensor:
    """The `2**num_bits_per_symbol` points of square QAM, `[2**k]` complex.

    Even label bits give the real part, odd ones the imaginary part, each
    through Gray-labelled PAM. With `normalize`, the average power is 1.
    """
    k = num_bits_per_symbol
    if not (isinstance(k, int) and k > 0 and k % 2 == 0):
        raise ValueError(f"num_bits_per_symbol must be a positive even integer, got {k}")
    labels = _labels(k).to(torch.float64)
    c = torch.complex(_pam_gray_rows(labels[:, 0::2]), _pam_gray_rows(labels[:, 1::2]))
    return (_unit_power(c) if normalize else c).to(dtype)


def pam(num_bits_per_symbol: int, normalize: bool = True,
        dtype: torch.dtype = torch.complex64) -> Tensor:
    """The `2**num_bits_per_symbol` points of Gray-labelled PAM, `[2**k]`, as
    complex numbers with zero imaginary part. With `normalize`, the average
    power is 1."""
    k = num_bits_per_symbol
    if not (isinstance(k, int) and k > 0):
        raise ValueError(f"num_bits_per_symbol must be a positive integer, got {k}")
    c = _pam_gray_rows(_labels(k).to(torch.float64)).to(torch.complex128)
    return (_unit_power(c) if normalize else c).to(dtype)


class Constellation(nn.Module):
    """A constellation for the mapper and demapper.

    :param constellation_type: "qam", "pam" or "custom".
    :param num_bits_per_symbol: bits per point, e.g. 4 for 16-QAM.
    :param points: `[2**num_bits_per_symbol]` complex, for "custom" only. Pass
        an `nn.Parameter` (or a tensor that requires grad) to train it.
    :param normalize: scale custom points to unit average power.
    :param center: shift custom points to zero mean.
    :param dtype: `torch.complex64` or `torch.complex128`.
    :param device: where the points live.

    Calling it returns the points, `[2**num_bits_per_symbol]` complex.
    """

    def __init__(self, constellation_type: str, num_bits_per_symbol: int,
                 points: Tensor | None = None, normalize: bool = False,
                 center: bool = False, dtype: torch.dtype = torch.complex64,
                 device: torch.device | str | None = None):
        super().__init__()
        if constellation_type not in ("qam", "pam", "custom"):
            raise ValueError(f"constellation_type must be qam, pam or custom, "
                             f"got {constellation_type!r}")
        if (points is None) == (constellation_type == "custom"):
            raise ValueError("points are given for, and only for, a custom constellation")
        self.constellation_type = constellation_type
        self.num_bits_per_symbol = num_bits_per_symbol
        self.num_points = 2**num_bits_per_symbol
        self.normalize = normalize
        self.center = center

        if constellation_type == "custom":
            if points.shape != (self.num_points,):
                raise ValueError(f"points must have shape [{self.num_points}], "
                                 f"got {list(points.shape)}")
            if isinstance(points, nn.Parameter):
                self.points = points
            else:
                self.register_buffer("points", points.to(dtype=dtype, device=device))
        else:
            make = qam if constellation_type == "qam" else pam
            self.register_buffer("points", make(num_bits_per_symbol, dtype=dtype).to(device))

    def forward(self) -> Tensor:
        x = self.points
        if self.constellation_type == "custom":
            if self.center:
                x = x - x.mean()
            if self.normalize:
                x = _unit_power(x)
        return x

    def show(self, labels: bool = True, figsize: tuple[float, float] = (7, 7)):
        """Scatter-plot the constellation points with optional bit labels."""
        import matplotlib.pyplot as plt
        import numpy as np

        p = self().detach().cpu().numpy()
        maxval = float(np.max(np.abs(p))) * 1.05
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111)
        ax.set_xlim(-maxval, maxval)
        ax.set_ylim(-maxval, maxval)
        ax.scatter(np.real(p), np.imag(p))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Real Part")
        ax.set_ylabel("Imaginary Part")
        ax.grid(True, which="both", axis="both")
        ax.set_title("Constellation Plot")
        if labels:
            for j, point in enumerate(p):
                ax.annotate(np.binary_repr(j, self.num_bits_per_symbol),
                            (np.real(point), np.imag(point)))
        return fig


def check_or_create(constellation_type: str | None, num_bits_per_symbol: int | None,
                    constellation: Constellation | None, dtype: torch.dtype,
                    device: torch.device | str | None) -> Constellation:
    """The given constellation, or a new QAM or PAM one: how the mapper and
    demapper accept either."""
    if constellation is not None:
        return constellation
    if constellation_type in ("qam", "pam") and num_bits_per_symbol is not None:
        return Constellation(constellation_type, num_bits_per_symbol, dtype=dtype, device=device)
    raise ValueError("give a constellation, or a constellation_type of qam or pam "
                     "and num_bits_per_symbol")

"""Unit conversions, the Eb/N0-to-N0 conversion, small helpers, the
interfaces of the PHY abstraction, and BLER table interpolation.

Follows `sionna/phy/utils/misc.py` in Sionna 2.2.1 (kind a, plain PyTorch;
`sim_ber` is in `sim_ber.py`):

- `lin_to_db`, `db_to_lin`, `watt_to_dbm`, `dbm_to_watt`, `ebnodb2no`,
  `hard_decisions`, `sample_bernoulli`;
- `to_list`, `dict_keys_to_int`, `scalar_to_shaped_tensor`, `DeepUpdateDict`;
- `MCSDecoder`, `TransportBlock`, `SingleLinkChannel`: the interfaces that the
  system level (`sys/phy_abstraction.py`) calls, implemented for 5G NR in
  `phy/nr/utils.py`;
- `Interpolate`, `SplineGriddataInterpolation`: interpolation of BLER tables,
  on a grid (a spline of log10 BLER) and from scattered points (`griddata`).
  They need SciPy (the `sys` extra), imported when they run.
"""

import math
from abc import ABC, abstractmethod
from numbers import Integral, Real
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

__all__ = [
    "lin_to_db",
    "db_to_lin",
    "watt_to_dbm",
    "dbm_to_watt",
    "ebnodb2no",
    "hard_decisions",
    "sample_bernoulli",
    "to_list",
    "dict_keys_to_int",
    "scalar_to_shaped_tensor",
    "DeepUpdateDict",
    "Interpolate",
    "SplineGriddataInterpolation",
    "MCSDecoder",
    "TransportBlock",
    "SingleLinkChannel",
]

Device = torch.device | str | None


def _as_real(x, dtype: torch.dtype, device: Device) -> Tensor:
    if isinstance(x, Tensor):
        return x.to(dtype=dtype, device=device if device is not None else x.device)
    return torch.as_tensor(x, dtype=dtype, device=device)


def lin_to_db(x, dtype: torch.dtype = torch.float32, device: Device = None) -> Tensor:
    """`10 log10(x)`."""
    return 10.0 * torch.log10(_as_real(x, dtype, device))


def db_to_lin(x, dtype: torch.dtype = torch.float32, device: Device = None) -> Tensor:
    """`10^(x/10)`."""
    return torch.pow(10.0, _as_real(x, dtype, device) / 10.0)


def watt_to_dbm(x_w, dtype: torch.dtype = torch.float32, device: Device = None) -> Tensor:
    """Power in watt to dBm."""
    return lin_to_db(x_w, dtype, device) + 30.0


def dbm_to_watt(x_dbm, dtype: torch.dtype = torch.float32, device: Device = None) -> Tensor:
    """Power in dBm to watt."""
    return db_to_lin(x_dbm, dtype, device) * 1e-3


def ebnodb2no(
    ebno_db,
    num_bits_per_symbol: int,
    coderate: float,
    resource_grid=None,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
) -> Tensor:
    """Noise variance `N0` for a given `Eb/N0` in dB, assuming unit signal power.

    `N0 = E_s / (Eb/N0 * r * k)`, where `k` is `num_bits_per_symbol` and `r` the
    code rate. Without a resource grid, `E_s` is 1. With one, it accounts for the
    streams sharing the power, the cyclic-prefix overhead, and the pilot and
    nulled resource elements that carry no data.
    """
    if isinstance(num_bits_per_symbol, bool) or not isinstance(num_bits_per_symbol, Integral):
        raise TypeError("num_bits_per_symbol must be an integer")
    if num_bits_per_symbol <= 0:
        raise ValueError(f"num_bits_per_symbol must be positive, got {num_bits_per_symbol}")
    if isinstance(coderate, bool) or not isinstance(coderate, Real):
        raise TypeError("coderate must be a real number")
    if not math.isfinite(coderate) or not 0 < coderate <= 1:
        raise ValueError(f"coderate must be finite and in (0, 1], got {coderate}")

    ebno = db_to_lin(ebno_db, dtype, device)

    energy_per_symbol = 1.0
    if resource_grid is not None:
        rg = resource_grid
        energy_per_symbol /= rg.num_streams_per_tx
        cp_overhead = rg.cyclic_prefix_length / rg.fft_size
        # Guard carriers and the nulled DC carrier are not counted.
        num_syms = rg.num_ofdm_symbols * (1 + cp_overhead) * rg.num_effective_subcarriers
        energy_per_symbol *= num_syms / rg.num_data_symbols

    return energy_per_symbol / (ebno * coderate * num_bits_per_symbol)


def hard_decisions(llr: Tensor) -> Tensor:
    """`1.0` where the LLR is positive, `0.0` elsewhere."""
    return (llr > 0).to(llr.dtype)


def sample_bernoulli(
    shape,
    p,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Boolean samples that are `True` with probability `p`, broadcast over `shape`."""
    if isinstance(p, Real) and not isinstance(p, Tensor):
        if not (math.isfinite(p) and 0.0 <= p <= 1.0):
            raise ValueError(f"p must be finite and in [0, 1], got {p}")
    elif not isinstance(p, Tensor):
        # A list or array is cheap to check on the host; a device tensor is not.
        p = torch.as_tensor(p, dtype=dtype, device=device)
    return torch.rand(tuple(shape), dtype=dtype, device=device, generator=generator) < p


# ---------------------------------------------------------------------------
# Small helpers


def to_list(x: Any) -> list | None:
    """`x` as a list: a string or a scalar becomes `[x]`, a sequence a list,
    and `None` stays `None`."""
    if x is None:
        return None
    if isinstance(x, str) or not hasattr(x, "__len__"):
        return [x]
    return list(x)


def dict_keys_to_int(x: Any) -> Any:
    """A dict with its keys converted to `int` where they can be (JSON keys
    are strings); anything else unchanged."""
    if not isinstance(x, dict):
        return x
    out = {}
    for key, value in x.items():
        try:
            key = int(key)
        except ValueError:
            pass
        out[key] = value
    return out


def scalar_to_shaped_tensor(inp, dtype: torch.dtype, shape: list[int],
                            device: Device = None) -> Tensor:
    """A tensor of `shape` from a number or a scalar tensor (filled), or from a
    tensor of exactly that shape."""
    if isinstance(inp, (int, float, bool)):
        return torch.full(shape, inp, dtype=dtype, device=device)
    device = inp.device if device is None else device
    if inp.dim() == 0:
        return inp.to(dtype=dtype, device=device) + torch.zeros(shape, dtype=dtype, device=device)
    if list(inp.shape) != list(shape):
        raise ValueError(f"Inconsistent shape: expected {list(shape)}, got {list(inp.shape)}")
    return inp.to(dtype=dtype, device=device)


class DeepUpdateDict(dict):
    """A dict whose `deep_update` merges nested dicts key by key."""

    def deep_update(self, delta: dict, stop_at_keys=()) -> None:
        """Merge `delta` in: a key whose old and new values are both dicts is
        merged recursively, unless it is in `stop_at_keys`; any other key is
        overwritten."""
        _deep_update(self, delta, to_list(stop_at_keys))


def _deep_update(orig: dict, delta: dict, stop_at_keys: list) -> None:
    for key, value in delta.items():
        if (key in orig and isinstance(value, dict) and isinstance(orig[key], dict)
                and key not in stop_at_keys):
            _deep_update(orig[key], value, stop_at_keys)
        else:
            orig[key] = value


# ---------------------------------------------------------------------------
# The interfaces of the PHY abstraction


class MCSDecoder(nn.Module):
    """Maps an MCS index to `(modulation_order, target_coderate)`.

    Called as `decoder(mcs_index, mcs_table_index, mcs_category,
    check_index_validity=True, **kwargs)`; subclasses implement `forward`.
    """

    def forward(self, mcs_index, mcs_table_index, mcs_category, check_index_validity=True,
                **kwargs) -> tuple[Tensor, Tensor]:
        raise NotImplementedError("Subclasses must implement 'forward'.")


class TransportBlock(nn.Module, ABC):
    """Splits a transport block into code blocks: from the modulation order,
    target code rate and number of coded bits, returns `(cb_size, num_cb)`."""

    @abstractmethod
    def forward(self, modulation_order, target_coderate, num_coded_bits,
                **kwargs) -> tuple[Tensor, Tensor]:
        ...


class SingleLinkChannel(nn.Module, ABC):
    """A coded link over one channel, simulated end to end: called as
    `channel(batch_size, ebno_db)`, returns `(bits, bits_hat)`, e.g. for
    `sim_ber` when computing BLER tables.

    The number of coded bits follows from the other three settings, rounded
    up to whole symbols: `ceil(num_info_bits / target_coderate /
    num_bits_per_symbol) * num_bits_per_symbol`.
    """

    def __init__(self, num_bits_per_symbol: int | None, num_info_bits: int | None,
                 target_coderate: float | None, dtype: torch.dtype = torch.float32,
                 device: Device = None):
        super().__init__()
        self.dtype, self.device = dtype, device
        self._num_bits_per_symbol = self._num_info_bits = None
        self._target_coderate = self._num_coded_bits = None
        if num_bits_per_symbol is not None:
            self.num_bits_per_symbol = num_bits_per_symbol
        if target_coderate is not None:
            self.target_coderate = target_coderate
        if num_info_bits is not None:
            self.num_info_bits = num_info_bits

    @property
    def num_bits_per_symbol(self) -> int | None:
        return self._num_bits_per_symbol

    @num_bits_per_symbol.setter
    def num_bits_per_symbol(self, value: int) -> None:
        if not value > 0:
            raise ValueError("num_bits_per_symbol must be a positive integer")
        self._num_bits_per_symbol = int(value)
        self.set_num_coded_bits()

    @property
    def num_info_bits(self) -> int | None:
        return self._num_info_bits

    @num_info_bits.setter
    def num_info_bits(self, value: int) -> None:
        if not value > 0:
            raise ValueError("num_info_bits must be a positive integer")
        self._num_info_bits = int(value)
        self.set_num_coded_bits()

    @property
    def target_coderate(self) -> float | None:
        return self._target_coderate

    @target_coderate.setter
    def target_coderate(self, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("target_coderate must be a real number")
        if not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError("target_coderate must be finite and within (0, 1]")
        self._target_coderate = float(value)
        self.set_num_coded_bits()

    @property
    def num_coded_bits(self) -> float | None:
        return self._num_coded_bits

    def set_num_coded_bits(self) -> None:
        """Recompute `num_coded_bits` once all three settings are known."""
        if None not in (self._num_info_bits, self._target_coderate, self._num_bits_per_symbol):
            m = self._num_bits_per_symbol
            self._num_coded_bits = np.ceil(self._num_info_bits / self._target_coderate / m) * m

    @abstractmethod
    def forward(self, batch_size: int, ebno_db: float) -> tuple[Tensor, Tensor]:
        ...


# ---------------------------------------------------------------------------
# BLER table interpolation


class Interpolate(ABC):
    """Interpolation of a function of two variables, `z(x, y)`, onto the grid
    `x_interp` x `y_interp`, giving `[len(x_interp), len(y_interp)]`."""

    @abstractmethod
    def unstruct(self, z: np.ndarray, x: np.ndarray, y: np.ndarray, x_interp: np.ndarray,
                 y_interp: np.ndarray, **kwargs) -> np.ndarray:
        """From scattered samples `z[i] = z(x[i], y[i])`."""

    @abstractmethod
    def struct(self, z: np.ndarray, x: np.ndarray, y: np.ndarray, x_interp: np.ndarray,
               y_interp: np.ndarray, **kwargs) -> np.ndarray:
        """From samples on a grid, `z[i, j] = z(x[i], y[j])`."""


class SplineGriddataInterpolation(Interpolate):
    """`struct`: a tensor-product spline through log10 of the samples (BLERs
    span decades), back to linear scale; zeros are taken as 100 times smaller
    than the smallest non-zero value, and results below that value become 0.
    `unstruct`: `scipy.interpolate.griddata` (linear by default; NaN outside
    the samples' convex hull)."""

    def struct(self, z, x, y, x_interp, y_interp, spline_degree: int = 1,
               **kwargs) -> np.ndarray:
        from scipy.interpolate import RectBivariateSpline
        if len(x) <= spline_degree:
            raise ValueError("Too few points for interpolation")
        is_zero = z == 0
        if np.all(is_zero):
            return np.zeros((len(x_interp), len(y_interp)), dtype=float)
        if is_zero.any():
            log_z = np.zeros(z.shape)
            log_z[~is_zero] = np.log10(z[~is_zero])
            floor = log_z[~is_zero].min()
            log_z[is_zero] = floor - 2
        else:
            log_z, floor = np.log10(z), -np.inf
        spline = RectBivariateSpline(x, y, log_z, kx=spline_degree, ky=spline_degree)
        out = np.power(10, spline(x_interp, y_interp))
        out[out < 10**floor] = 0
        return out

    def unstruct(self, z, x, y, x_interp, y_interp, griddata_method: str = "linear",
                 **kwargs) -> np.ndarray:
        from scipy.interpolate import griddata
        y_grid, x_grid = np.meshgrid(y_interp, x_interp)
        return griddata(list(zip(y, x)), z, (y_grid, x_grid), method=griddata_method)

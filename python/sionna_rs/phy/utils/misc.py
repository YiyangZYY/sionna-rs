"""Unit conversions, the Eb/N0-to-N0 conversion, and small tensor helpers.

Follows `lin_to_db`, `db_to_lin`, `watt_to_dbm`, `dbm_to_watt`, `ebnodb2no`,
`hard_decisions` and `sample_bernoulli` in Sionna 2.2.1's
`sionna/phy/utils/misc.py` (kind a, plain PyTorch).
"""

import math
from numbers import Integral, Real

import torch
from torch import Tensor

__all__ = [
    "lin_to_db",
    "db_to_lin",
    "watt_to_dbm",
    "dbm_to_watt",
    "ebnodb2no",
    "hard_decisions",
    "sample_bernoulli",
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

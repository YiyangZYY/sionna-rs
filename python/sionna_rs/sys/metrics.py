"""System-level link-budget and interference-geometry metrics.

Follows `sionna/sys/metrics.py` in Sionna 2.2.1 (kind a, plain PyTorch) and
3GPP TR 38.901 Section 7.8 system calibration definitions:

- `coupling_loss_db`: negative path gain [dB];
- `received_power_dbm`: transmit power minus coupling loss [dBm];
- `serving_indices`: minimum-coupling-loss base-station association;
- `geometry_sir_db`, `geometry_sinr_db`, `wideband_sir_db`: log-domain
  interference-geometry SIR and SINR metrics invariant to large offsets.
"""

import math

import torch
from torch import Tensor

from sionna_rs._ops.sys import metrics as _metrics_ops

__all__ = [
    "coupling_loss_db",
    "received_power_dbm",
    "serving_indices",
    "geometry_sir_db",
    "geometry_sinr_db",
    "wideband_sir_db",
]

Device = torch.device | str | None
_DB_TO_NEPER = math.log(10.0) / 10.0
_NEPER_TO_DB = 10.0 / math.log(10.0)


def _to_tensor(value, dtype: torch.dtype = torch.float32, device: Device = None) -> Tensor:
    if isinstance(value, Tensor):
        return value.to(dtype=dtype, device=device if device is not None else value.device)
    return torch.as_tensor(value, dtype=dtype, device=device)


def _check_all(predicate: Tensor, message: str) -> None:
    """Validate that every element of a Boolean tensor is true (compile-safe)."""
    cond = torch.all(predicate)
    if torch.compiler.is_compiling():
        # pylint: disable-next=protected-access
        torch._assert_async(cond, message)
    elif not bool(cond):
        raise ValueError(message)


def _log_interference_ratio(relative_power_db: Tensor, serving: Tensor) -> Tensor:
    """Natural logarithm of total non-serving power relative to the serving link."""
    bs_indices = torch.arange(relative_power_db.shape[-1], device=relative_power_db.device)
    non_serving = bs_indices != serving.unsqueeze(-1)
    relative_power_neper = relative_power_db * _DB_TO_NEPER
    return torch.logsumexp(
        torch.where(
            non_serving,
            relative_power_neper,
            torch.full_like(relative_power_neper, -torch.inf),
        ),
        dim=-1,
    )


def coupling_loss_db(
    path_gain_db,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
) -> Tensor:
    """Coupling loss [dB] from path gain [dB]: `CL = -G`."""
    return -_to_tensor(path_gain_db, dtype=dtype, device=device)


def received_power_dbm(
    tx_power_dbm,
    coupling_loss,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
) -> Tensor:
    """Received power [dBm] from transmit power [dBm] and coupling loss [dB]."""
    cl = _to_tensor(coupling_loss, dtype=dtype, device=device)
    tx = _to_tensor(tx_power_dbm, dtype=dtype, device=cl.device)
    return tx - cl


def serving_indices(coupling_loss: Tensor) -> Tensor:
    """Serving BS index `[...]` minimizing coupling loss `[..., num_bs]`."""
    return torch.argmin(coupling_loss, dim=-1)


def geometry_sir_db(
    coupling_loss,
    serving: Tensor | None = None,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
) -> Tensor:
    """Geometry SIR [dB] from coupling losses `[..., num_bs]` assuming equal BS power.

    Evaluated in the log domain from relative gains so common offsets cancel
    without underflow or overflow.
    """
    cl = _to_tensor(coupling_loss, dtype=dtype, device=device)
    if serving is None and not cl.requires_grad and _metrics_ops.runs(cl):
        _, sir_db = _metrics_ops.geometry_sinr(-cl, noise_power_dbm=None)
        return sir_db
    if serving is None:
        serving = serving_indices(cl)
    else:
        serving = torch.as_tensor(serving, dtype=torch.int64, device=cl.device)

    desired_cl = torch.take_along_dim(cl, serving.unsqueeze(-1), dim=-1).squeeze(-1)
    relative_power_db = desired_cl.unsqueeze(-1) - cl  # [..., num_bs]
    log_interference_ratio = _log_interference_ratio(relative_power_db, serving)
    return -_NEPER_TO_DB * log_interference_ratio


def geometry_sinr_db(
    coupling_loss,
    tx_power_dbm,
    bandwidth_hz,
    noise_figure_db,
    serving: Tensor | None = None,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
) -> Tensor:
    """Geometry SINR [dB] from coupling losses `[..., num_bs]` and thermal noise.

    Thermal noise power is `N [dBm] = -174 + 10 log10(B [Hz]) + F [dB]`.
    """
    cl = _to_tensor(coupling_loss, dtype=dtype, device=device)
    auto_serving = serving is None
    if auto_serving:
        serving = serving_indices(cl)
    else:
        serving = torch.as_tensor(serving, dtype=torch.int64, device=cl.device)

    rx_dbm = received_power_dbm(tx_power_dbm, cl, dtype=dtype, device=cl.device)
    desired_dbm = torch.take_along_dim(rx_dbm, serving.unsqueeze(-1), dim=-1).squeeze(-1)
    relative_power_db = rx_dbm - desired_dbm.unsqueeze(-1)
    log_interference_ratio = _log_interference_ratio(relative_power_db, serving)

    bandwidth = _to_tensor(bandwidth_hz, dtype=dtype, device=cl.device)
    if bandwidth.numel() == 0:
        raise ValueError("`bandwidth_hz` must contain finite, positive values")
    _check_all(
        torch.isfinite(bandwidth) & (bandwidth > 0.0),
        "`bandwidth_hz` must contain finite, positive values",
    )

    noise_figure = _to_tensor(noise_figure_db, dtype=dtype, device=cl.device)
    noise_dbm = -174.0 + 10.0 * torch.log10(bandwidth) + noise_figure
    if (
        auto_serving
        and not cl.requires_grad
        and not rx_dbm.requires_grad
        and not noise_dbm.requires_grad
        and _metrics_ops.runs(rx_dbm, noise_dbm)
    ):
        _, sinr_db = _metrics_ops.geometry_sinr(rx_dbm, noise_power_dbm=noise_dbm)
        return sinr_db
    log_noise_ratio = (noise_dbm - desired_dbm) * _DB_TO_NEPER
    log_denominator_ratio = torch.logaddexp(log_interference_ratio, log_noise_ratio)
    return -_NEPER_TO_DB * log_denominator_ratio


def wideband_sir_db(
    coupling_loss,
    serving: Tensor | None = None,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
) -> Tensor:
    """Wideband SIR [dB] from coupling losses `[..., num_bs]` (3GPP TR 38.901 Phase 2)."""
    return geometry_sir_db(coupling_loss, serving=serving, dtype=dtype, device=device)

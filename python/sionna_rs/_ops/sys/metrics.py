"""Fused serving-BS selection and geometry SIR/SINR as a PyTorch custom
operation: `sionna_rs::sys_geometry_sinr`.

Registered with `torch.library.custom_op`, so it works with `torch.compile`
and CUDA graphs. PyTorch allocates every output; the engine
(`_native.sys.metrics`) writes into it on PyTorch's current stream.
"""

from typing import Optional

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import aligned, padded, raw


def _native_mod():
    return _native.sys.metrics


@torch.library.custom_op("sionna_rs::sys_geometry_sinr", mutates_args=())
def _sys_geometry_sinr(
    rx_power_dbm: Tensor,
    noise_power_dbm: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    n, num_bs = rx_power_dbm.shape
    if n == 0:
        return (
            rx_power_dbm.new_empty(0, dtype=torch.int32),
            rx_power_dbm.new_empty(0),
        )

    rx = padded(aligned(rx_power_dbm), fill=0.0)
    if noise_power_dbm is not None:
        noise = padded(aligned(noise_power_dbm), fill=float("-inf"))
        noise_ptr = noise.data_ptr()
    else:
        noise = None
        noise_ptr = 0

    m = rx.shape[0]
    out_serving = torch.empty(m, dtype=torch.int32, device=rx.device)
    out_sinr_db = torch.empty(m, dtype=rx.dtype, device=rx.device)
    _native_mod().geometry_sinr(
        out_serving.data_ptr(),
        out_sinr_db.data_ptr(),
        rx.data_ptr(),
        noise_ptr,
        m,
        num_bs,
        *raw(rx),
    )
    return out_serving[:n], out_sinr_db[:n]


@_sys_geometry_sinr.register_fake
def _(rx_power_dbm, noise_power_dbm=None):
    n = rx_power_dbm.shape[0]
    return (
        rx_power_dbm.new_empty(n, dtype=torch.int32),
        rx_power_dbm.new_empty(n),
    )


def runs(rx_power_dbm: Tensor, noise_power_dbm: Optional[Tensor] = None) -> bool:
    """Whether the engine runs `sys_geometry_sinr` for these tensors."""
    if not hasattr(_native, "sys") or not hasattr(_native.sys, "metrics"):
        return False
    if rx_power_dbm.ndim < 1 or rx_power_dbm.shape[-1] == 0:
        return False
    if noise_power_dbm is not None:
        if (
            noise_power_dbm.device != rx_power_dbm.device
            or noise_power_dbm.dtype != rx_power_dbm.dtype
        ):
            return False
    if rx_power_dbm.device.type == "cpu":
        return rx_power_dbm.dtype in (torch.float32, torch.float64)
    return (
        rx_power_dbm.device.type == "cuda"
        and _native.HAS_CUDA
        and rx_power_dbm.dtype == torch.float32
    )


def geometry_sinr(
    rx_power_dbm: Tensor,
    noise_power_dbm: Optional[Tensor | float] = None,
) -> tuple[Tensor, Tensor]:
    """Compute `(serving_idx, sir_or_sinr_db)` from `rx_power_dbm` `[..., num_bs]`.

    Pass `noise_power_dbm=None` for SIR, or a scalar/tensor broadcastable to
    `rx_power_dbm.shape[:-1]` for SINR.
    """
    if rx_power_dbm.ndim < 1:
        raise ValueError("rx_power_dbm must have at least 1 dimension [..., num_bs]")
    batch_shape = rx_power_dbm.shape[:-1]
    num_bs = rx_power_dbm.shape[-1]
    n = rx_power_dbm.numel() // num_bs if num_bs > 0 else 0

    noise_flat: Optional[Tensor]
    if noise_power_dbm is None:
        noise_flat = None
    else:
        if not isinstance(noise_power_dbm, Tensor):
            noise_t = torch.tensor(
                noise_power_dbm, dtype=rx_power_dbm.dtype, device=rx_power_dbm.device
            )
        else:
            noise_t = noise_power_dbm.to(
                dtype=rx_power_dbm.dtype, device=rx_power_dbm.device
            )
        noise_flat = noise_t.expand(batch_shape).reshape(n)

    serving, sinr_db = _sys_geometry_sinr(rx_power_dbm.reshape(n, num_bs), noise_flat)
    return serving.reshape(batch_shape), sinr_db.reshape(batch_shape)

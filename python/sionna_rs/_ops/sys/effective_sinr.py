"""Exponential Effective SINR Mapping (EESM) as a PyTorch custom operation:
`sionna_rs::eesm`.

Registered with `torch.library.custom_op`, so it works with `torch.compile` and
CUDA graphs. PyTorch allocates the output; the engine
(`_native.sys.effective_sinr`) writes into it on PyTorch's current stream.
"""

import math

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import aligned, padded, raw

_effective_sinr = _native.sys.effective_sinr


@torch.library.custom_op("sionna_rs::eesm", mutates_args=())
def _eesm(
    sinr: Tensor,
    beta: Tensor,
    sinr_eff_min: float,
    sinr_eff_max: float,
) -> Tensor:
    batch, num_re = sinr.shape
    if batch == 0:
        return sinr.new_empty(0)
    sinr = padded(aligned(sinr))
    beta = padded(aligned(beta), fill=1.0)
    padded_batch = sinr.shape[0]
    sinr_eff = sinr.new_empty(padded_batch)
    _effective_sinr.eesm(
        sinr_eff.data_ptr(),
        sinr.data_ptr(),
        beta.data_ptr(),
        padded_batch,
        num_re,
        float(sinr_eff_min),
        float(sinr_eff_max),
        *raw(sinr),
    )
    return sinr_eff[:batch]


@_eesm.register_fake
def _(
    sinr: Tensor,
    beta: Tensor,
    sinr_eff_min: float,
    sinr_eff_max: float,
) -> Tensor:
    return sinr.new_empty(sinr.shape[0])


def runs(sinr: Tensor, beta: Tensor) -> bool:
    """Whether the engine runs `eesm` for these inputs:
    CPU in float32/float64, or CUDA in a CUDA build in float32."""
    if sinr.device != beta.device or sinr.dtype != beta.dtype:
        return False
    if sinr.device.type == "cpu":
        return sinr.dtype in (torch.float32, torch.float64)
    return (
        sinr.device.type == "cuda"
        and _native.HAS_CUDA
        and sinr.dtype == torch.float32
    )


def eesm(
    sinr: Tensor,
    beta: Tensor,
    sinr_eff_min: float,
    sinr_eff_max: float,
) -> Tensor:
    """Computes EESM effective SINR over the last axis of `sinr`.

    - `sinr`: `[..., num_re]` post-equalization linear SINR (`<= 0` means unused);
    - `beta`: broadcastable to `[...]` per-row EESM beta parameter;
    - `sinr_eff_min`, `sinr_eff_max`: linear clamp bounds.

    Returns `[...]` linear effective SINR (`0.0` where no REs are active).
    """
    if sinr.dim() < 1:
        raise ValueError(f"sinr must have at least 1 dim [..., num_re], got {list(sinr.shape)}")
    batch_shape = sinr.shape[:-1]
    num_re = sinr.shape[-1]
    batch = math.prod(batch_shape) if batch_shape else 1
    beta_exp = beta.expand(batch_shape) if batch_shape else beta.reshape(())
    out = _eesm(
        sinr.reshape(batch, num_re),
        beta_exp.reshape(batch),
        float(sinr_eff_min),
        float(sinr_eff_max),
    )
    return out.reshape(batch_shape)

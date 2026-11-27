"""Proportional-fair SU-MIMO scheduling as a PyTorch custom operation:
`sionna_rs::pf_schedule_sumimo`.

Registered with `torch.library.custom_op`, so it works with `torch.compile` and
CUDA graphs. PyTorch allocates every output; the engine
(`_native.sys.scheduling`) writes into them on PyTorch's current stream.
"""

import math

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import aligned, padded, raw

_scheduling = _native.sys.scheduling


@torch.library.custom_op("sionna_rs::pf_schedule_sumimo", mutates_args=())
def _pf_schedule_sumimo(
    rate_last_slot: Tensor,
    rate_achievable_curr_slot: Tensor,
    rate_achieved_past: Tensor,
    beta: float,
    num_streams_per_ut: int,
) -> tuple[Tensor, Tensor, Tensor]:
    batch, num_ofdm_sym, num_subcarriers, num_ut = rate_achievable_curr_slot.shape
    if batch == 0:
        return (
            torch.empty(
                0,
                num_ofdm_sym,
                num_subcarriers,
                num_ut,
                num_streams_per_ut,
                dtype=torch.bool,
                device=rate_last_slot.device,
            ),
            torch.empty_like(rate_achieved_past),
            torch.empty_like(rate_achievable_curr_slot),
        )

    rate_last = padded(aligned(rate_last_slot))
    rate_curr = padded(aligned(rate_achievable_curr_slot))
    rate_past_in = padded(aligned(rate_achieved_past), fill=1.0)
    padded_batch = rate_last.shape[0]

    is_scheduled = torch.empty(
        padded_batch,
        num_ofdm_sym,
        num_subcarriers,
        num_ut,
        num_streams_per_ut,
        dtype=torch.bool,
        device=rate_last.device,
    )
    rate_past_out = torch.empty_like(rate_past_in)
    pf_metric = torch.empty_like(rate_curr)

    _scheduling.pf_schedule_sumimo(
        is_scheduled.data_ptr(),
        rate_past_out.data_ptr(),
        pf_metric.data_ptr(),
        rate_last.data_ptr(),
        rate_curr.data_ptr(),
        rate_past_in.data_ptr(),
        padded_batch,
        num_ofdm_sym,
        num_subcarriers,
        num_ut,
        num_streams_per_ut,
        float(beta),
        *raw(rate_last),
    )
    return is_scheduled[:batch], rate_past_out[:batch], pf_metric[:batch]


@_pf_schedule_sumimo.register_fake
def _(
    rate_last_slot: Tensor,
    rate_achievable_curr_slot: Tensor,
    rate_achieved_past: Tensor,
    beta: float,
    num_streams_per_ut: int,
) -> tuple[Tensor, Tensor, Tensor]:
    batch, num_ofdm_sym, num_subcarriers, num_ut = rate_achievable_curr_slot.shape
    return (
        torch.empty(
            batch,
            num_ofdm_sym,
            num_subcarriers,
            num_ut,
            num_streams_per_ut,
            dtype=torch.bool,
            device=rate_last_slot.device,
        ),
        torch.empty_like(rate_achieved_past),
        torch.empty_like(rate_achievable_curr_slot),
    )


def runs(
    rate_last_slot: Tensor,
    rate_achievable_curr_slot: Tensor,
    rate_achieved_past: Tensor,
) -> bool:
    """Whether the engine runs `pf_schedule_sumimo` for these inputs:
    CPU in float32/float64, or CUDA in a CUDA build in float32."""
    if not (
        rate_last_slot.device == rate_achievable_curr_slot.device == rate_achieved_past.device
        and rate_last_slot.dtype == rate_achievable_curr_slot.dtype == rate_achieved_past.dtype
    ):
        return False
    if rate_last_slot.device.type == "cpu":
        return rate_last_slot.dtype in (torch.float32, torch.float64)
    return (
        rate_last_slot.device.type == "cuda"
        and _native.HAS_CUDA
        and rate_last_slot.dtype == torch.float32
    )


def pf_schedule_sumimo(
    rate_last_slot: Tensor,
    rate_achievable_curr_slot: Tensor,
    rate_achieved_past: Tensor,
    beta: float,
    num_streams_per_ut: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Proportional-fair SU-MIMO scheduling in Sionna's shapes.

    - `rate_last_slot`: `[..., num_ut]`
    - `rate_achievable_curr_slot`: `[..., num_ofdm_sym, num_subcarriers, num_ut]`
    - `rate_achieved_past`: `[..., num_ut]`

    Returns `(is_scheduled, rate_achieved_past_out, pf_metric)` with shapes:
    - `is_scheduled`: `[..., num_ofdm_sym, num_subcarriers, num_ut, num_streams_per_ut]` (`bool`)
    - `rate_achieved_past_out`: `[..., num_ut]`
    - `pf_metric`: `[..., num_ofdm_sym, num_subcarriers, num_ut]`
    """
    if rate_achievable_curr_slot.dim() < 3:
        raise ValueError(
            "rate_achievable_curr_slot must have at least 3 dims "
            f"[..., num_ofdm_sym, num_subcarriers, num_ut], got {list(rate_achievable_curr_slot.shape)}"
        )
    batch_shape = rate_achievable_curr_slot.shape[:-3]
    num_ofdm_sym, num_subcarriers, num_ut = rate_achievable_curr_slot.shape[-3:]
    expected_ut = (*batch_shape, num_ut)
    if tuple(rate_last_slot.shape) != expected_ut:
        raise ValueError(
            f"rate_last_slot shape {list(rate_last_slot.shape)} does not match {list(expected_ut)}"
        )
    if tuple(rate_achieved_past.shape) != expected_ut:
        raise ValueError(
            f"rate_achieved_past shape {list(rate_achieved_past.shape)} does not match {list(expected_ut)}"
        )

    batch = math.prod(batch_shape) if batch_shape else 1
    is_sched, past_out, pf_metric = _pf_schedule_sumimo(
        rate_last_slot.reshape(batch, num_ut),
        rate_achievable_curr_slot.reshape(batch, num_ofdm_sym, num_subcarriers, num_ut),
        rate_achieved_past.reshape(batch, num_ut),
        float(beta),
        int(num_streams_per_ut),
    )
    return (
        is_sched.reshape(*batch_shape, num_ofdm_sym, num_subcarriers, num_ut, num_streams_per_ut),
        past_out.reshape(*batch_shape, num_ut),
        pf_metric.reshape(*batch_shape, num_ofdm_sym, num_subcarriers, num_ut),
    )

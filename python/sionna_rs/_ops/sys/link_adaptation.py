"""Link adaptation as PyTorch custom operations:
`sionna_rs::illa`, `sionna_rs::illa_select`, and `sionna_rs::olla_update`.

Registered with `torch.library.custom_op` so they work with `torch.compile`
and CUDA graphs. PyTorch allocates every output; the Rust/CUDA engine
(`_native.sys.link_adaptation`) writes into it on PyTorch's current stream.
"""

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import aligned, padded, raw

_la = _native.sys.link_adaptation


def runs(x: Tensor) -> bool:
    """True when the Rust/CUDA engine can execute link adaptation for tensor `x`."""
    if x.device.type == "cpu":
        return x.dtype in (torch.float32, torch.float64)
    return x.device.type == "cuda" and _native.HAS_CUDA and x.dtype == torch.float32


@torch.library.custom_op("sionna_rs::illa", mutates_args=())
def _illa(
    sinr_eff: Tensor,
    num_allocated_re: Tensor,
    mcs_category: Tensor,
    mcs_table_index: Tensor,
    bler_table: Tensor,
    snr_db_min: float,
    snr_db_delta: float,
    cbs_min: float,
    cbs_delta: float,
    bler_target: float,
    fill_mcs_value: int,
    transform_precoding: bool,
    pi2bpsk: bool,
) -> tuple[Tensor, Tensor]:
    n = sinr_eff.shape[0]
    if n == 0:
        return (
            torch.empty(0, dtype=torch.int32, device=sinr_eff.device),
            torch.empty(0, dtype=torch.int32, device=sinr_eff.device),
        )
    sinr_a = aligned(sinr_eff)
    re_a = aligned(num_allocated_re.to(torch.int32))
    cat_a = aligned(mcs_category.to(torch.int32))
    tbl_a = aligned(mcs_table_index.to(torch.int32))
    table_a = aligned(bler_table.to(sinr_a.dtype))

    num_cat, num_tables, num_mcs, num_cbs, num_snr = table_a.shape
    out_mcs = torch.empty(n, dtype=torch.int32, device=sinr_a.device)
    out_low = torch.empty(n, dtype=torch.int32, device=sinr_a.device)
    _la.illa(
        out_mcs.data_ptr(),
        out_low.data_ptr(),
        sinr_a.data_ptr(),
        re_a.data_ptr(),
        cat_a.data_ptr(),
        tbl_a.data_ptr(),
        table_a.data_ptr(),
        num_cat,
        num_tables,
        num_mcs,
        num_cbs,
        num_snr,
        float(snr_db_min),
        float(snr_db_delta),
        float(cbs_min),
        float(cbs_delta),
        n,
        float(bler_target),
        int(fill_mcs_value),
        bool(transform_precoding),
        bool(pi2bpsk),
        *raw(sinr_a),
    )
    return out_mcs, out_low


@_illa.register_fake
def _(
    sinr_eff,
    num_allocated_re,
    mcs_category,
    mcs_table_index,
    bler_table,
    snr_db_min,
    snr_db_delta,
    cbs_min,
    cbs_delta,
    bler_target,
    fill_mcs_value,
    transform_precoding,
    pi2bpsk,
):
    return (
        torch.empty(sinr_eff.shape[0], dtype=torch.int32, device=sinr_eff.device),
        torch.empty(sinr_eff.shape[0], dtype=torch.int32, device=sinr_eff.device),
    )


@torch.library.custom_op("sionna_rs::illa_select", mutates_args=())
def _illa_select(
    tbler_per_mcs: Tensor,
    num_allocated_re: Tensor,
    bler_target: float,
    fill_mcs_value: int,
) -> tuple[Tensor, Tensor]:
    n, num_mcs = tbler_per_mcs.shape
    if n == 0:
        return (
            torch.empty(0, dtype=torch.int32, device=tbler_per_mcs.device),
            torch.empty(0, dtype=torch.int32, device=tbler_per_mcs.device),
        )
    tbler_p = padded(aligned(tbler_per_mcs), fill=1.0)
    re_p = padded(aligned(num_allocated_re.to(torch.int32)), fill=0)
    rows = tbler_p.shape[0]

    out_mcs = torch.empty(rows, dtype=torch.int32, device=tbler_p.device)
    out_low = torch.empty(rows, dtype=torch.int32, device=tbler_p.device)
    _la.illa_select(
        out_mcs.data_ptr(),
        out_low.data_ptr(),
        tbler_p.data_ptr(),
        re_p.data_ptr(),
        rows,
        num_mcs,
        float(bler_target),
        int(fill_mcs_value),
        *raw(tbler_p),
    )
    return out_mcs[:n], out_low[:n]


@_illa_select.register_fake
def _(tbler_per_mcs, num_allocated_re, bler_target, fill_mcs_value):
    return (
        torch.empty(tbler_per_mcs.shape[0], dtype=torch.int32, device=tbler_per_mcs.device),
        torch.empty(tbler_per_mcs.shape[0], dtype=torch.int32, device=tbler_per_mcs.device),
    )


@torch.library.custom_op("sionna_rs::olla_update", mutates_args=())
def _olla_update(
    offset: Tensor,
    harq_feedback: Tensor,
    sinr_eff: Tensor,
    sinr_eff_db_last: Tensor,
    delta_up: float,
    delta_down: float,
    offset_min: float,
    offset_max: float,
) -> tuple[Tensor, Tensor, Tensor]:
    n = offset.shape[0]
    if n == 0:
        return offset.new_empty(0), offset.new_empty(0), offset.new_empty(0)
    off_p = padded(aligned(offset), fill=0.0)
    fb_p = padded(aligned(harq_feedback.to(torch.int32)), fill=-1)
    sinr_p = padded(aligned(sinr_eff), fill=0.0)
    db_p = padded(aligned(sinr_eff_db_last), fill=0.0)
    rows = off_p.shape[0]

    out_off = offset.new_empty(rows)
    out_db = offset.new_empty(rows)
    out_lin = offset.new_empty(rows)
    _la.olla_update(
        out_off.data_ptr(),
        out_db.data_ptr(),
        out_lin.data_ptr(),
        off_p.data_ptr(),
        fb_p.data_ptr(),
        sinr_p.data_ptr(),
        db_p.data_ptr(),
        rows,
        float(delta_up),
        float(delta_down),
        float(offset_min),
        float(offset_max),
        *raw(off_p),
    )
    return out_off[:n], out_db[:n], out_lin[:n]


@_olla_update.register_fake
def _(
    offset,
    harq_feedback,
    sinr_eff,
    sinr_eff_db_last,
    delta_up,
    delta_down,
    offset_min,
    offset_max,
):
    return (
        torch.empty_like(offset),
        torch.empty_like(offset),
        torch.empty_like(offset),
    )


def _broadcast_int_flat(
    x: int | Tensor, shape: torch.Size, device: torch.device
) -> Tensor:
    if isinstance(x, Tensor):
        t = x.to(dtype=torch.int32, device=device)
    else:
        t = torch.as_tensor(x, dtype=torch.int32, device=device)
    return t.expand(shape).reshape(-1).contiguous()


def illa(
    sinr_eff: Tensor,
    num_allocated_re: Tensor,
    bler_table: Tensor,
    mcs_category: int | Tensor = 0,
    mcs_table_index: int | Tensor = 1,
    snr_db_min: float = -5.0,
    snr_db_delta: float = 0.1,
    cbs_min: float = 24.0,
    cbs_delta: float = 100.0,
    bler_target: float = 0.1,
    fill_mcs_value: int = 0,
    transform_precoding: bool = False,
    pi2bpsk: bool = False,
) -> tuple[Tensor, Tensor]:
    """Full CPU ILLA returning `(mcs_index, lowest_available_mcs)` with shape `sinr_eff.shape`.

    Accepts `bler_table` of shape `[num_cat, num_tables, num_mcs, num_cbs, num_snr]`
    or `[num_cat, num_mcs, num_cbs, num_snr]` (expanded to `num_tables = 1`).
    """
    shape = sinr_eff.shape
    dev = sinr_eff.device
    table = bler_table.unsqueeze(1) if bler_table.ndim == 4 else bler_table
    mcs, low = _illa(
        sinr_eff.reshape(-1).contiguous(),
        num_allocated_re.to(dtype=torch.int32, device=dev).reshape(-1).contiguous(),
        _broadcast_int_flat(mcs_category, shape, dev),
        _broadcast_int_flat(mcs_table_index, shape, dev),
        table.contiguous(),
        float(snr_db_min),
        float(snr_db_delta),
        float(cbs_min),
        float(cbs_delta),
        float(bler_target),
        int(fill_mcs_value),
        bool(transform_precoding),
        bool(pi2bpsk),
    )
    return mcs.reshape(shape), low.reshape(shape)


def illa_select(
    tbler_per_mcs: Tensor,
    num_allocated_re: Tensor,
    bler_target: float = 0.1,
    fill_mcs_value: int = 0,
) -> tuple[Tensor, Tensor]:
    """Fused ILLA selection from `[..., num_mcs, num_ut]` TBLER values.

    Returns `(mcs_index, lowest_available_mcs)` with shape `[..., num_ut]`.
    """
    # Input matches `InnerLoopLinkAdaptation`: [..., num_mcs, num_ut] -> [N, num_mcs]
    num_mcs = tbler_per_mcs.shape[-2]
    out_shape = num_allocated_re.shape
    tbler_flat = tbler_per_mcs.movedim(-2, -1).reshape(-1, num_mcs).contiguous()
    re_flat = num_allocated_re.to(dtype=torch.int32, device=tbler_per_mcs.device).reshape(-1)
    mcs, low = _illa_select(tbler_flat, re_flat, float(bler_target), int(fill_mcs_value))
    return mcs.reshape(out_shape), low.reshape(out_shape)


def olla_update(
    offset: Tensor,
    harq_feedback: Tensor,
    sinr_eff: Tensor,
    sinr_eff_db_last: Tensor,
    delta_up: float,
    delta_down: float,
    offset_min: float = -20.0,
    offset_max: float = 20.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Fused OLLA state update returning `(new_offset, new_sinr_eff_db_last, sinr_eff_offset_lin)`."""
    shape = offset.shape
    dtype, dev = offset.dtype, offset.device
    new_off, new_db, new_lin = _olla_update(
        offset.reshape(-1).contiguous(),
        harq_feedback.to(dtype=torch.int32, device=dev).reshape(-1).contiguous(),
        sinr_eff.to(dtype=dtype, device=dev).reshape(-1).contiguous(),
        sinr_eff_db_last.to(dtype=dtype, device=dev).reshape(-1).contiguous(),
        float(delta_up),
        float(delta_down),
        float(offset_min),
        float(offset_max),
    )
    return new_off.reshape(shape), new_db.reshape(shape), new_lin.reshape(shape)

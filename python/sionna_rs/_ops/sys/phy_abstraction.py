"""PHY-abstraction BLER lookup as a PyTorch custom operation:
`sionna_rs::phy_get_bler`.

Registered with `torch.library.custom_op`, so it works with `torch.compile`
and CUDA graphs. PyTorch allocates every output; the engine
(`_native.sys.phy_abstraction`) writes into it on PyTorch's current stream.
"""

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import aligned, padded, raw


def _native_mod():
    return _native.sys.phy_abstraction


@torch.library.custom_op("sionna_rs::phy_get_bler", mutates_args=())
def _phy_get_bler(
    mcs_index: Tensor,
    mcs_table_index: Tensor,
    mcs_category: Tensor,
    cb_size: Tensor,
    num_cb: Tensor,
    sinr_eff: Tensor,
    bler_table_interp: Tensor,
    snr_min: float,
    snr_delta: float,
    cbs_min: float,
    cbs_delta: float,
) -> tuple[Tensor, Tensor]:
    n = sinr_eff.shape[0]
    if n == 0:
        return sinr_eff.new_empty(0), sinr_eff.new_empty(0)

    if bler_table_interp.ndim == 4:
        num_cat, num_mcs, num_cbs, num_snr = bler_table_interp.shape
        num_tables = 1
    elif bler_table_interp.ndim == 5:
        num_cat, num_tables, num_mcs, num_cbs, num_snr = bler_table_interp.shape
    else:
        raise ValueError(
            "bler_table_interp must be 4D [num_cat, num_mcs, num_cbs, num_snr] "
            f"or 5D [num_cat, num_tables, num_mcs, num_cbs, num_snr], got {bler_table_interp.ndim}D"
        )

    mcs_i = padded(aligned(mcs_index), fill=0)
    tbl_i = padded(aligned(mcs_table_index), fill=1)
    cat_i = padded(aligned(mcs_category), fill=0)
    cbs_i = padded(aligned(cb_size), fill=0)
    ncb_i = padded(aligned(num_cb), fill=1)
    sinr = padded(aligned(sinr_eff), fill=1.0)
    table = aligned(bler_table_interp)

    m = sinr.shape[0]
    out_cbler = torch.empty(m, dtype=sinr.dtype, device=sinr.device)
    out_tbler = torch.empty(m, dtype=sinr.dtype, device=sinr.device)
    _native_mod().phy_get_bler(
        out_cbler.data_ptr(),
        out_tbler.data_ptr(),
        mcs_i.data_ptr(),
        tbl_i.data_ptr(),
        cat_i.data_ptr(),
        cbs_i.data_ptr(),
        ncb_i.data_ptr(),
        sinr.data_ptr(),
        table.data_ptr(),
        m,
        num_cat,
        num_tables,
        num_mcs,
        num_cbs,
        num_snr,
        snr_min,
        snr_delta,
        cbs_min,
        cbs_delta,
        *raw(sinr),
    )
    return out_cbler[:n], out_tbler[:n]


@_phy_get_bler.register_fake
def _(
    mcs_index,
    mcs_table_index,
    mcs_category,
    cb_size,
    num_cb,
    sinr_eff,
    bler_table_interp,
    snr_min,
    snr_delta,
    cbs_min,
    cbs_delta,
):
    return torch.empty_like(sinr_eff), torch.empty_like(sinr_eff)


def runs(sinr_eff: Tensor, bler_table_interp: Tensor) -> bool:
    """Whether the engine runs `phy_get_bler` for these tensors."""
    if not hasattr(_native, "sys") or not hasattr(_native.sys, "phy_abstraction"):
        return False
    if sinr_eff.device != bler_table_interp.device:
        return False
    if sinr_eff.dtype != bler_table_interp.dtype:
        return False
    if bler_table_interp.ndim not in (4, 5):
        return False
    if sinr_eff.device.type == "cpu":
        return sinr_eff.dtype in (torch.float32, torch.float64)
    return (
        sinr_eff.device.type == "cuda"
        and _native.HAS_CUDA
        and sinr_eff.dtype == torch.float32
    )


def phy_get_bler(
    mcs_index: int | Tensor,
    mcs_category: int | Tensor,
    cb_size: int | Tensor,
    num_cb: int | Tensor,
    sinr_eff: Tensor,
    bler_table_interp: Tensor,
    snr_min: float,
    snr_delta: float,
    cbs_min: float,
    cbs_delta: float,
    mcs_table_index: int | Tensor = 1,
) -> tuple[Tensor, Tensor]:
    """Compute `(cbler, tbler)` for arbitrary broadcastable batch shapes.

    - `sinr_eff`: `[...]` linear effective SINR;
    - `bler_table_interp`: `[num_cat, num_mcs, num_cbs, num_snr]` or
      `[num_cat, num_tables, num_mcs, num_cbs, num_snr]`;
    - `mcs_table_index`: 1-based table index (defaults to `1`).
    """
    dev = sinr_eff.device
    dtype = sinr_eff.dtype
    if bler_table_interp.dtype != dtype or bler_table_interp.device != dev:
        raise ValueError("sinr_eff and bler_table_interp must share dtype and device")

    def _as_i32(val: int | Tensor) -> Tensor:
        if isinstance(val, Tensor):
            return val.to(dtype=torch.int32, device=dev)
        return torch.full((), int(val), dtype=torch.int32, device=dev)

    mcs_t, tbl_t, cat_t, cbs_t, ncb_t, sinr_t = torch.broadcast_tensors(
        _as_i32(mcs_index),
        _as_i32(mcs_table_index),
        _as_i32(mcs_category),
        _as_i32(cb_size),
        _as_i32(num_cb),
        sinr_eff,
    )
    out_shape = sinr_t.shape
    n = sinr_t.numel()
    cbler, tbler = _phy_get_bler(
        mcs_t.reshape(n),
        tbl_t.reshape(n),
        cat_t.reshape(n),
        cbs_t.reshape(n),
        ncb_t.reshape(n),
        sinr_t.reshape(n),
        bler_table_interp,
        float(snr_min),
        float(snr_delta),
        float(cbs_min),
        float(cbs_delta),
    )
    return cbler.reshape(out_shape), tbler.reshape(out_shape)

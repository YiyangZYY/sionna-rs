"""Transmit power control as PyTorch custom operations:
`sionna_rs::ul_open_loop_pc` and `sionna_rs::dl_fair_pc`.

Registered with `torch.library.custom_op` so they work with `torch.compile`
and CUDA graphs. PyTorch allocates every output; the Rust/CUDA engine
(`_native.sys.power_control`) writes into it on PyTorch's current stream.
"""

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import aligned, padded, raw

_pc = _native.sys.power_control


def runs(x: Tensor) -> bool:
    """True when the Rust/CUDA engine can execute power control for tensor `x`."""
    if x.device.type == "cpu":
        return x.dtype in (torch.float32, torch.float64)
    return x.device.type == "cuda" and _native.HAS_CUDA and x.dtype == torch.float32


@torch.library.custom_op("sionna_rs::ul_open_loop_pc", mutates_args=())
def _ul_open_loop_pc(
    pathloss: Tensor,
    num_rb: Tensor,
    alpha: Tensor,
    p0_dbm: Tensor,
    ut_max_power_dbm: Tensor,
) -> Tensor:
    n = pathloss.shape[0]
    if n == 0:
        return pathloss.new_empty(0)
    pl_p = padded(aligned(pathloss), fill=1.0)
    rb_p = padded(aligned(num_rb), fill=0.0)
    a_p = padded(aligned(alpha), fill=1.0)
    p0_p = padded(aligned(p0_dbm), fill=-90.0)
    pmax_p = padded(aligned(ut_max_power_dbm), fill=26.0)
    rows = pl_p.shape[0]
    out = pathloss.new_empty(rows)
    _pc.ul_open_loop_pc(
        out.data_ptr(),
        pl_p.data_ptr(),
        rb_p.data_ptr(),
        a_p.data_ptr(),
        p0_p.data_ptr(),
        pmax_p.data_ptr(),
        rows,
        *raw(pl_p),
    )
    return out[:n]


@_ul_open_loop_pc.register_fake
def _(pathloss, num_rb, alpha, p0_dbm, ut_max_power_dbm):
    return torch.empty_like(pathloss)


@torch.library.custom_op("sionna_rs::dl_fair_pc", mutates_args=())
def _dl_fair_pc(
    pathloss: Tensor,
    i_plus_n: Tensor,
    num_re: Tensor,
    bs_max_power_dbm: Tensor,
    guar_ratio: Tensor,
    fairness: float,
    eps_x: float,
    eps_y: float,
    max_n_iter: int,
) -> tuple[Tensor, Tensor, Tensor]:
    batch, num_ut = pathloss.shape
    if batch == 0 or num_ut == 0:
        return (
            pathloss.new_empty(batch, num_ut),
            pathloss.new_empty(batch, num_ut),
            pathloss.new_empty(batch),
        )
    pl_p = padded(aligned(pathloss), fill=1.0)
    ipn_p = padded(aligned(i_plus_n), fill=1.0)
    re_p = padded(aligned(num_re), fill=0.0)
    pmax_p = padded(aligned(bs_max_power_dbm), fill=56.0)
    rho_p = padded(aligned(guar_ratio), fill=0.0)
    rows = pl_p.shape[0]

    out_p = pathloss.new_empty(rows, num_ut)
    out_u = pathloss.new_empty(rows, num_ut)
    out_mu = pathloss.new_empty(rows)
    _pc.dl_fair_pc(
        out_p.data_ptr(),
        out_u.data_ptr(),
        out_mu.data_ptr(),
        pl_p.data_ptr(),
        ipn_p.data_ptr(),
        re_p.data_ptr(),
        pmax_p.data_ptr(),
        rho_p.data_ptr(),
        rows,
        num_ut,
        float(fairness),
        float(eps_x),
        float(eps_y),
        int(max_n_iter),
        *raw(pl_p),
    )
    return out_p[:batch], out_u[:batch], out_mu[:batch]


@_dl_fair_pc.register_fake
def _(
    pathloss,
    i_plus_n,
    num_re,
    bs_max_power_dbm,
    guar_ratio,
    fairness,
    eps_x,
    eps_y,
    max_n_iter,
):
    return (
        torch.empty_like(pathloss),
        torch.empty_like(pathloss),
        pathloss.new_empty(pathloss.shape[0]),
    )


def _broadcast_flat(
    x: float | Tensor, shape: torch.Size, dtype: torch.dtype, device: torch.device
) -> Tensor:
    if isinstance(x, Tensor):
        t = x.to(dtype=dtype, device=device)
    else:
        t = torch.as_tensor(x, dtype=dtype, device=device)
    return t.expand(shape).reshape(-1).contiguous()


def ul_open_loop_pc(
    pathloss: Tensor,
    num_allocated_subcarriers: Tensor,
    alpha: float | Tensor = 1.0,
    p0_dbm: float | Tensor = -90.0,
    ut_max_power_dbm: float | Tensor = 26.0,
) -> Tensor:
    """Open-loop uplink transmit power [W] per user (`[..., num_ut]`)."""
    shape = pathloss.shape
    dtype, dev = pathloss.dtype, pathloss.device
    num_rb = torch.ceil(num_allocated_subcarriers.to(dtype=dtype, device=dev) / 12.0)
    out = _ul_open_loop_pc(
        pathloss.reshape(-1).contiguous(),
        num_rb.reshape(-1).contiguous(),
        _broadcast_flat(alpha, shape, dtype, dev),
        _broadcast_flat(p0_dbm, shape, dtype, dev),
        _broadcast_flat(ut_max_power_dbm, shape, dtype, dev),
    )
    return out.reshape(shape)


def dl_fair_pc(
    pathloss: Tensor,
    interference_plus_noise: float | Tensor,
    num_allocated_re: int | float | Tensor,
    bs_max_power_dbm: float | Tensor = 56.0,
    guaranteed_power_ratio: float | Tensor = 0.5,
    fairness: float = 0.0,
    eps_x: float = 1e-5,
    eps_y: float = 1e-4,
    max_n_iter: int = 100,
) -> tuple[Tensor, Tensor, Tensor]:
    """Alpha-fair downlink transmit power allocation returning `(tx_power, utility, mu_inv_star)`."""
    batch_shape = pathloss.shape[:-1]
    num_ut = pathloss.shape[-1]
    batch = pathloss.numel() // num_ut if num_ut > 0 else 0
    dtype, dev = pathloss.dtype, pathloss.device

    pl_2d = pathloss.reshape(batch, num_ut).contiguous()
    ipn_2d = _broadcast_flat(interference_plus_noise, pathloss.shape, dtype, dev).reshape(
        batch, num_ut
    )
    re_2d = _broadcast_flat(num_allocated_re, pathloss.shape, dtype, dev).reshape(batch, num_ut)
    pmax_1d = _broadcast_flat(bs_max_power_dbm, batch_shape, dtype, dev)
    rho_1d = _broadcast_flat(guaranteed_power_ratio, batch_shape, dtype, dev)

    tx_p, util, mu_inv = _dl_fair_pc(
        pl_2d,
        ipn_2d,
        re_2d,
        pmax_1d,
        rho_1d,
        float(fairness),
        float(eps_x),
        float(eps_y),
        int(max_n_iter),
    )
    return (
        tx_p.reshape(*batch_shape, num_ut),
        util.reshape(*batch_shape, num_ut),
        mu_inv.reshape(batch_shape),
    )

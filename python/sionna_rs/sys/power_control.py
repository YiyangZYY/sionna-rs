"""Transmit power control for Sionna SYS.

Follows `open_loop_uplink_power_control` and `downlink_fair_power_control` in
Sionna 2.2.1's `sionna/sys/power_control.py` (kind a, plain PyTorch).

- `open_loop_uplink_power_control`: 3GPP TS 38.213 Section 7.1.1 open-loop
  uplink power control (ignoring closed-loop and transport-format terms).
- `downlink_fair_power_control`: alpha-fair downlink power allocation across
  users served by a single base station via nested bisection on the KKT
  conditions (Mo & Walrand, 2000).
"""

import torch
from torch import Tensor

from sionna_rs._ops.sys import power_control as _pc_ops
from sionna_rs.phy.utils import (
    bisection_method,
    dbm_to_watt,
    lin_to_db,
    scalar_to_shaped_tensor,
)

__all__ = ["open_loop_uplink_power_control", "downlink_fair_power_control"]

Device = torch.device | str | None


def _to_tensor(x: float | Tensor, dtype: torch.dtype, device: torch.device) -> Tensor:
    if isinstance(x, Tensor):
        return x.to(dtype=dtype, device=device)
    return torch.as_tensor(x, dtype=dtype, device=device)


# ---------------------------------------------------------------------------
# Open-loop uplink power control (3GPP TS 38.213 Section 7.1.1)


def open_loop_uplink_power_control(
    pathloss: Tensor,
    num_allocated_subcarriers: Tensor,
    alpha: float | Tensor = 1.0,
    p0_dbm: float | Tensor = -90.0,
    ut_max_power_dbm: float | Tensor = 26.0,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
) -> Tensor:
    """Open-loop uplink transmit power [W] per user (3GPP TS 38.213, 7.1.1).

    Computes ``P_UL = min(P_0 + alpha * PL + 10 * log10(#PRB), P_max)`` [dBm]
    and converts to Watts, with zero power when no PRBs are allocated.

    :param pathloss: `[..., num_ut]` pathloss per user in linear scale.
    :param num_allocated_subcarriers: `[..., num_ut]` allocated subcarriers per user.
    :param alpha: `[..., num_ut]` or scalar pathloss compensation factor in `[0, 1]`.
    :param p0_dbm: `[..., num_ut]` or scalar target received power per PRB [dBm].
    :param ut_max_power_dbm: `[..., num_ut]` or scalar maximum UT transmit power [dBm].
    :param dtype: Floating-point dtype for calculations and output.
    :param device: Target device; defaults to `pathloss.device`.
    :return: `[..., num_ut]` uplink transmit power [W].
    """
    if pathloss.shape != num_allocated_subcarriers.shape:
        raise ValueError(
            "Inconsistent input shapes: 'pathloss' and "
            "'num_allocated_subcarriers' must have the same shape"
        )

    dev = pathloss.device if device is None else torch.device(device)
    pathloss_t = pathloss.to(dtype=dtype, device=dev)
    if (
        not pathloss_t.requires_grad
        and not (isinstance(alpha, Tensor) and alpha.requires_grad)
        and not (isinstance(p0_dbm, Tensor) and p0_dbm.requires_grad)
        and not (isinstance(ut_max_power_dbm, Tensor) and ut_max_power_dbm.requires_grad)
        and _pc_ops.runs(pathloss_t)
    ):
        return _pc_ops.ul_open_loop_pc(
            pathloss_t,
            num_allocated_subcarriers.to(device=dev),
            alpha=_to_tensor(alpha, dtype, dev) if isinstance(alpha, Tensor) else float(alpha),
            p0_dbm=_to_tensor(p0_dbm, dtype, dev) if isinstance(p0_dbm, Tensor) else float(p0_dbm),
            ut_max_power_dbm=(
                _to_tensor(ut_max_power_dbm, dtype, dev)
                if isinstance(ut_max_power_dbm, Tensor)
                else float(ut_max_power_dbm)
            ),
        )

    pathloss_db = lin_to_db(pathloss_t, dtype=dtype, device=dev)  # [..., num_ut], dB
    alpha_t = _to_tensor(alpha, dtype, dev)
    p0_t = _to_tensor(p0_dbm, dtype, dev)
    max_power_t = _to_tensor(ut_max_power_dbm, dtype, dev)

    # 12 subcarriers per PRB
    num_prb = torch.ceil(
        num_allocated_subcarriers.to(dtype=dtype, device=dev) / 12
    ).to(torch.int32)  # [..., num_ut]

    zero = torch.zeros((), dtype=dtype, device=dev)
    tx_power_per_ut = torch.where(
        num_prb > 0,
        dbm_to_watt(
            p0_t + alpha_t * pathloss_db + lin_to_db(num_prb, dtype=dtype, device=dev),
            dtype=dtype,
            device=dev,
        ),
        zero,
    )
    return torch.minimum(tx_power_per_ut, dbm_to_watt(max_power_t, dtype=dtype, device=dev))


# ---------------------------------------------------------------------------
# Downlink alpha-fair power control


def downlink_fair_power_control(
    pathloss: Tensor,
    interference_plus_noise: float | Tensor,
    num_allocated_re: int | Tensor,
    bs_max_power_dbm: float | Tensor = 56.0,
    guaranteed_power_ratio: float | Tensor = 0.5,
    fairness: float | Tensor = 0.0,
    return_lagrangian: bool = False,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
    **kwargs,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
    """Alpha-fair downlink transmit power allocation across users of one BS.

    Solves the KKT conditions for maximizing the sum of alpha-fair utilities
    ``g^(f)(r_u * log(1 + p_u * q_u))`` subject to ``sum_u r_u p_u = P_max``
    and ``r_u p_u >= rho * P_max / U_sched``, where ``q_u = 1 / (PL_u * I_u)``.

    :param pathloss: `[..., num_ut]` pathloss per user in linear scale.
    :param interference_plus_noise: `[..., num_ut]` or scalar interference plus noise [W].
    :param num_allocated_re: `[..., num_ut]` or scalar allocated resource elements per user.
    :param bs_max_power_dbm: `[...]` or scalar maximum BS transmit power [dBm].
    :param guaranteed_power_ratio: Guaranteed fraction of uniform power in `[0, 1]`.
    :param fairness: Non-negative fairness parameter (`0`: waterfilling, `1`: PF).
    :param return_lagrangian: If `True`, also return inverse Lagrangian `mu_inv_star`.
    :param dtype: Floating-point dtype for calculations and outputs.
    :param device: Target device; defaults to `pathloss.device`.
    :param kwargs: Forwarded to `bisection_method` (e.g. `eps_x`, `eps_y`, `max_n_iter`).
    :return: `(tx_power, utility)` or `(tx_power, utility, mu_inv_star)`.
    """
    fairness_val = float(fairness.item()) if isinstance(fairness, Tensor) else float(fairness)
    if not (fairness_val >= 0.0):
        raise ValueError("fairness parameter must be non-negative")

    if isinstance(guaranteed_power_ratio, Tensor):
        valid_ratio = bool(
            ((guaranteed_power_ratio >= 0) & (guaranteed_power_ratio <= 1)).all()
        )
    else:
        valid_ratio = 0.0 <= guaranteed_power_ratio <= 1.0
    if not valid_ratio:
        raise ValueError("guaranteed_power_ratio must be in [0, 1]")

    dev = pathloss.device if device is None else torch.device(device)
    batch_shape = list(pathloss.shape[:-1])
    num_ut = pathloss.shape[-1]
    zero = torch.zeros((), dtype=dtype, device=dev)
    one = torch.ones((), dtype=dtype, device=dev)

    pathloss = pathloss.to(dtype=dtype, device=dev)  # [..., num_ut]
    num_re = scalar_to_shaped_tensor(
        num_allocated_re, dtype, batch_shape + [num_ut], device=dev
    )  # [..., num_ut]
    i_plus_n = _to_tensor(interference_plus_noise, dtype, dev)
    guar_ratio = _to_tensor(guaranteed_power_ratio, dtype, dev)

    _rust_kwargs_ok = set(kwargs.keys()) <= {"eps_x", "eps_y", "max_n_iter"}
    if (
        _rust_kwargs_ok
        and not pathloss.requires_grad
        and not i_plus_n.requires_grad
        and not guar_ratio.requires_grad
        and not (isinstance(bs_max_power_dbm, Tensor) and bs_max_power_dbm.requires_grad)
        and _pc_ops.runs(pathloss)
    ):
        tx_power, utility, mu_inv_star = _pc_ops.dl_fair_pc(
            pathloss,
            i_plus_n,
            num_re,
            bs_max_power_dbm=(
                _to_tensor(bs_max_power_dbm, dtype, dev)
                if isinstance(bs_max_power_dbm, Tensor)
                else float(bs_max_power_dbm)
            ),
            guaranteed_power_ratio=guar_ratio,
            fairness=fairness_val,
            eps_x=float(kwargs.get("eps_x", 1e-5)),
            eps_y=float(kwargs.get("eps_y", 1e-4)),
            max_n_iter=int(kwargs.get("max_n_iter", 100)),
        )
        if return_lagrangian:
            return tx_power, utility, mu_inv_star
        return tx_power, utility

    max_power_bs = scalar_to_shaped_tensor(
        dbm_to_watt(bs_max_power_dbm, dtype=dtype, device=dev),
        dtype,
        batch_shape,
        device=dev,
    )  # [...], W

    # Batches with no allocated resources receive zero power budget.
    max_power_bs = torch.where(num_re.sum(dim=-1) > 0, max_power_bs, zero)

    # Per-RE search bounds [p_left, p_right] for each user.
    num_scheduled = (num_re > 0).to(dtype).sum(dim=-1)  # [...]
    p_left = (guar_ratio * max_power_bs / num_scheduled).unsqueeze(-1) / num_re
    p_left = torch.where(num_re == 0, zero, p_left)  # [..., num_ut]

    p_right = max_power_bs.unsqueeze(-1) / num_re
    p_right = torch.where(num_re == 0, zero, p_right)  # [..., num_ut]

    # Channel quality q_u = 1 / (pathloss * interference_plus_noise)
    cq = 1.0 / (pathloss * i_plus_n)  # [..., num_ut]
    fairness_t = torch.as_tensor(fairness_val, dtype=dtype, device=dev)

    def get_p_star_mu(mu_inv: Tensor) -> Tensor:
        if fairness_val == 0.0:
            return torch.maximum(mu_inv.unsqueeze(-1) - torch.pow(cq, -1), p_left)

        def kkt(p: Tensor) -> Tensor:
            log_pow = torch.pow(num_re * torch.log(one + p * cq), fairness_t)
            return cq * mu_inv.unsqueeze(-1) - log_pow * (one + p * cq)

        p_star, _ = bisection_method(
            kkt,
            p_left,
            p_right,
            expand_to_right=False,
            expand_to_left=False,
            regula_falsi=False,
            **kwargs,
        )
        return p_star

    def constraint_slackness(mu_inv: Tensor) -> Tensor:
        return max_power_bs - (num_re * get_p_star_mu(mu_inv)).sum(dim=-1)

    mu_inv_left = torch.full(batch_shape, 0.0, dtype=dtype, device=dev)
    mu_inv_right = torch.full(batch_shape, 1000.0, dtype=dtype, device=dev)
    mu_inv_star, _ = bisection_method(
        constraint_slackness,
        mu_inv_left,
        mu_inv_right,
        expand_to_right=True,
        expand_to_left=False,
        regula_falsi=False,
        **kwargs,
    )

    tx_power_per_re = get_p_star_mu(mu_inv_star)  # [..., num_ut], W/RE
    tx_power = tx_power_per_re * num_re  # [..., num_ut], W
    utility = num_re * torch.log(one + tx_power_per_re * cq)  # [..., num_ut]

    if return_lagrangian:
        return tx_power, utility, mu_inv_star
    return tx_power, utility

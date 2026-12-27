"""Macro-fused multi-slot system-level simulation (`simulate_slots`)."""

from __future__ import annotations

from torch import Tensor

from sionna_rs._ops.sys import sim as _sim_ops
from sionna_rs.sys.phy_abstraction import PHYAbstraction


def simulate_slots(
    pathloss: Tensor,
    interference_plus_noise: Tensor,
    rate_achievable: Tensor,
    *,
    phy_abstraction: PHYAbstraction | None = None,
    pf_beta: float = 0.98,
    bs_max_power_dbm: float = 40.0,
    guaranteed_power_ratio: float = 0.5,
    fairness: float = 1.0,
    bler_target: float = 0.1,
    delta_up: float = 0.5,
    delta_down: float | None = None,
    offset_min: float = -20.0,
    offset_max: float = 20.0,
    mcs_category: int = 1,
    mcs_table_index: int = 1,
    seed: int = 42,
) -> dict[str, Tensor]:
    """Run an entire multi-slot SYS loop inside Rust without per-slot Python overhead.

    This fused loop runs on CPU. CUDA inputs are copied to host memory
    and the results are returned on the pathloss tensor's device.

    Each slot executes:
    ``PFSchedulerSUMIMO -> downlink_fair_power_control -> OLLA/ILLA -> PHYAbstraction -> HARQ``.

    Parameters
    ----------
    pathloss : Tensor, ``[batch, num_slots, num_ut]``
        Linear pathloss per UT and slot (``> 0``).
    interference_plus_noise : Tensor, ``[batch, num_slots, num_ut]``
        Interference-plus-noise power [W] per UT and slot (``> 0``).
    rate_achievable : Tensor, ``[batch, num_slots, num_ofdm_sym, num_freq_res, num_ut]``
        Estimated achievable rate per resource element and UT.
    phy_abstraction : PHYAbstraction | None
        Optional pre-initialized :class:`PHYAbstraction` providing the BLER table.

    Returns
    -------
    dict[str, Tensor]
        Dictionary of ``[batch, num_slots, num_ut]`` tensors: ``mcs``, ``harq``,
        ``num_decoded_bits``, ``num_allocated_re``, ``tx_power``, ``sinr_eff``,
        ``tbler``, ``olla_offset``.
    """
    phy = phy_abstraction if phy_abstraction is not None else PHYAbstraction(device="cpu")
    snr_min, _snr_max, snr_delta = phy.snr_db_interp_min_max_delta
    cbs_min, _cbs_max, cbs_delta = phy.cbs_interp_min_max_delta
    return _sim_ops.simulate_slots(
        pathloss,
        interference_plus_noise,
        rate_achievable,
        phy.bler_table_interp,
        snr_db_min=float(snr_min),
        snr_db_delta=float(snr_delta),
        cbs_min=float(cbs_min),
        cbs_delta=float(cbs_delta),
        pf_beta=pf_beta,
        bs_max_power_dbm=bs_max_power_dbm,
        guaranteed_power_ratio=guaranteed_power_ratio,
        fairness=fairness,
        bler_target=bler_target,
        delta_up=delta_up,
        delta_down=delta_down,
        offset_min=offset_min,
        offset_max=offset_max,
        mcs_category=mcs_category,
        mcs_table_index=mcs_table_index,
        seed=seed,
    )

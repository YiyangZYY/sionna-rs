"""PyTorch wrapper around `sionna_rs._native.sys.sim`."""

from __future__ import annotations

import torch
from torch import Tensor

from sionna_rs import _native


def simulate_slots(
    pathloss: Tensor,
    interference_plus_noise: Tensor,
    rate_achievable: Tensor,
    bler_table: Tensor,
    *,
    snr_db_min: float,
    snr_db_delta: float,
    cbs_min: float,
    cbs_delta: float,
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
    """Run `num_slots` fused SYS slots in Rust (`rayon` across `batch_size`)."""
    dev = pathloss.device
    pl_cpu = pathloss.detach().to(dtype=torch.float32, device="cpu").contiguous()
    if_cpu = interference_plus_noise.detach().to(dtype=torch.float32, device="cpu").contiguous()
    ra_cpu = rate_achievable.detach().to(dtype=torch.float32, device="cpu").contiguous()

    if bler_table.ndim == 4:
        tbl_5d = bler_table.unsqueeze(1)
    elif bler_table.ndim == 5:
        tbl_5d = bler_table
    else:
        raise ValueError(f"bler_table must be 4D or 5D, got {list(bler_table.shape)}")
    tbl_cpu = tbl_5d.detach().to(dtype=torch.float64, device="cpu").contiguous()

    if pl_cpu.ndim != 3:
        raise ValueError(f"pathloss must have shape [batch, num_slots, num_ut], got {list(pl_cpu.shape)}")
    batch_size, num_slots, num_ut = pl_cpu.shape
    if ra_cpu.ndim != 5 or ra_cpu.shape[0] != batch_size or ra_cpu.shape[1] != num_slots or ra_cpu.shape[4] != num_ut:
        raise ValueError(
            "rate_achievable must have shape [batch, num_slots, num_ofdm_sym, num_freq_res, num_ut], "
            f"got {list(ra_cpu.shape)}"
        )
    num_ofdm_sym, num_freq_res = ra_cpu.shape[2], ra_cpu.shape[3]
    num_cat, num_tables, num_mcs, num_cbs, num_snr = tbl_cpu.shape

    d_down = (
        float(delta_down)
        if delta_down is not None
        else float(delta_up) * float(bler_target) / max(1.0 - float(bler_target), 1e-6)
    )

    mcs_l, harq_l, bits_l, re_l, p_l, sinr_l, tbl_l, off_l = (
        _native.sys.sim.simulate_slots(
            pl_cpu.data_ptr(),
            if_cpu.data_ptr(),
            ra_cpu.data_ptr(),
            tbl_cpu.data_ptr(),
            batch_size,
            num_slots,
            num_ofdm_sym,
            num_freq_res,
            num_ut,
            num_cat,
            num_tables,
            num_mcs,
            num_cbs,
            num_snr,
            float(snr_db_min),
            float(snr_db_delta),
            float(cbs_min),
            float(cbs_delta),
            float(pf_beta),
            float(bs_max_power_dbm),
            float(guaranteed_power_ratio),
            float(fairness),
            float(bler_target),
            float(delta_up),
            d_down,
            float(offset_min),
            float(offset_max),
            int(mcs_category),
            int(mcs_table_index),
            int(seed),
        )
    )

    shape = (batch_size, num_slots, num_ut)
    return {
        "mcs": torch.tensor(mcs_l, dtype=torch.int32, device=dev).reshape(shape),
        "harq": torch.tensor(harq_l, dtype=torch.int32, device=dev).reshape(shape),
        "num_decoded_bits": torch.tensor(bits_l, dtype=torch.int32, device=dev).reshape(shape),
        "num_allocated_re": torch.tensor(re_l, dtype=torch.int32, device=dev).reshape(shape),
        "tx_power": torch.tensor(p_l, dtype=torch.float32, device=dev).reshape(shape),
        "sinr_eff": torch.tensor(sinr_l, dtype=torch.float32, device=dev).reshape(shape),
        "tbler": torch.tensor(tbl_l, dtype=torch.float32, device=dev).reshape(shape),
        "olla_offset": torch.tensor(off_l, dtype=torch.float32, device=dev).reshape(shape),
    }

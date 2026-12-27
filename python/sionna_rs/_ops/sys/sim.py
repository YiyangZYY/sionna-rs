"""Macro-fused multi-slot SYS simulation as a PyTorch custom operation:
`sionna_rs::sys_simulate_slots`.

Registered with `torch.library.custom_op` so it integrates cleanly with
`torch.compile`. PyTorch allocates every output buffer; `_native.sys.sim`
writes into them directly (zero-copy `data_ptr()` convention).
"""

from __future__ import annotations

import torch
from torch import Tensor

from sionna_rs import _native


@torch.library.custom_op("sionna_rs::sys_simulate_slots", mutates_args=())
def _sys_simulate_slots(
    pathloss: Tensor,
    interference_plus_noise: Tensor,
    rate_achievable: Tensor,
    bler_table_5d: Tensor,
    snr_db_min: float,
    snr_db_delta: float,
    cbs_min: float,
    cbs_delta: float,
    pf_beta: float,
    bs_max_power_dbm: float,
    guaranteed_power_ratio: float,
    fairness: float,
    bler_target: float,
    delta_up: float,
    delta_down: float,
    offset_min: float,
    offset_max: float,
    mcs_category: int,
    mcs_table_index: int,
    seed: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    # The native operation receives a single set of slot dimensions for all
    # buffers. Check the sizes before passing it any data pointers.
    if interference_plus_noise.shape != pathloss.shape:
        raise ValueError("interference_plus_noise must have the same shape as pathloss")
    if not pathloss.numel() or not rate_achievable.numel() or not bler_table_5d.numel():
        raise ValueError("slot inputs and the BLER table must be non-empty")
    dev = pathloss.device
    pl_cpu = pathloss.detach().to(dtype=torch.float32, device="cpu").contiguous()
    if_cpu = interference_plus_noise.detach().to(dtype=torch.float32, device="cpu").contiguous()
    ra_cpu = rate_achievable.detach().to(dtype=torch.float32, device="cpu").contiguous()
    tbl_cpu = bler_table_5d.detach().to(dtype=torch.float64, device="cpu").contiguous()

    batch_size, num_slots, num_ut = pl_cpu.shape
    num_ofdm_sym, num_freq_res = ra_cpu.shape[2], ra_cpu.shape[3]
    num_cat, num_tables, num_mcs, num_cbs, num_snr = tbl_cpu.shape
    shape = (batch_size, num_slots, num_ut)

    out_mcs = torch.empty(shape, dtype=torch.int32, device="cpu")
    out_harq = torch.empty(shape, dtype=torch.int32, device="cpu")
    out_bits = torch.empty(shape, dtype=torch.int32, device="cpu")
    out_re = torch.empty(shape, dtype=torch.int32, device="cpu")
    out_tx_power = torch.empty(shape, dtype=torch.float32, device="cpu")
    out_sinr_eff = torch.empty(shape, dtype=torch.float32, device="cpu")
    out_tbler = torch.empty(shape, dtype=torch.float32, device="cpu")
    out_olla_offset = torch.empty(shape, dtype=torch.float32, device="cpu")

    _native.sys.sim.simulate_slots(
        out_mcs.data_ptr(),
        out_harq.data_ptr(),
        out_bits.data_ptr(),
        out_re.data_ptr(),
        out_tx_power.data_ptr(),
        out_sinr_eff.data_ptr(),
        out_tbler.data_ptr(),
        out_olla_offset.data_ptr(),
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
        float(delta_down),
        float(offset_min),
        float(offset_max),
        int(mcs_category),
        int(mcs_table_index),
        int(seed),
    )

    if dev.type == "cpu":
        return (
            out_mcs,
            out_harq,
            out_bits,
            out_re,
            out_tx_power,
            out_sinr_eff,
            out_tbler,
            out_olla_offset,
        )
    return (
        out_mcs.to(dev),
        out_harq.to(dev),
        out_bits.to(dev),
        out_re.to(dev),
        out_tx_power.to(dev),
        out_sinr_eff.to(dev),
        out_tbler.to(dev),
        out_olla_offset.to(dev),
    )


@_sys_simulate_slots.register_fake
def _(
    pathloss,
    interference_plus_noise,
    rate_achievable,
    bler_table_5d,
    snr_db_min,
    snr_db_delta,
    cbs_min,
    cbs_delta,
    pf_beta,
    bs_max_power_dbm,
    guaranteed_power_ratio,
    fairness,
    bler_target,
    delta_up,
    delta_down,
    offset_min,
    offset_max,
    mcs_category,
    mcs_table_index,
    seed,
):
    shape = pathloss.shape
    return (
        pathloss.new_empty(shape, dtype=torch.int32),
        pathloss.new_empty(shape, dtype=torch.int32),
        pathloss.new_empty(shape, dtype=torch.int32),
        pathloss.new_empty(shape, dtype=torch.int32),
        pathloss.new_empty(shape, dtype=torch.float32),
        pathloss.new_empty(shape, dtype=torch.float32),
        pathloss.new_empty(shape, dtype=torch.float32),
        pathloss.new_empty(shape, dtype=torch.float32),
    )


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
    if pathloss.ndim != 3:
        raise ValueError(
            f"pathloss must have shape [batch, num_slots, num_ut], got {list(pathloss.shape)}"
        )
    batch_size, num_slots, num_ut = pathloss.shape
    if (
        rate_achievable.ndim != 5
        or rate_achievable.shape[0] != batch_size
        or rate_achievable.shape[1] != num_slots
        or rate_achievable.shape[4] != num_ut
    ):
        raise ValueError(
            "rate_achievable must have shape [batch, num_slots, num_ofdm_sym, num_freq_res, num_ut], "
            f"got {list(rate_achievable.shape)}"
        )
    if bler_table.ndim == 4:
        tbl_5d = bler_table.unsqueeze(1)
    elif bler_table.ndim == 5:
        tbl_5d = bler_table
    else:
        raise ValueError(f"bler_table must be 4D or 5D, got {list(bler_table.shape)}")

    d_down = (
        float(delta_down)
        if delta_down is not None
        else float(delta_up) * float(bler_target) / max(1.0 - float(bler_target), 1e-6)
    )

    mcs, harq, bits, re, tx_power, sinr_eff, tbler, olla_offset = _sys_simulate_slots(
        pathloss,
        interference_plus_noise,
        rate_achievable,
        tbl_5d,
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
    return {
        "mcs": mcs,
        "harq": harq,
        "num_decoded_bits": bits,
        "num_allocated_re": re,
        "tx_power": tx_power,
        "sinr_eff": sinr_eff,
        "tbler": tbler,
        "olla_offset": olla_offset,
    }

//! `_native.sys.sim`: PyO3 boundary for the macro-fused multi-slot SYS engine.

use super::ops;
use super::slots::SlotSimConfig;
use crate::python::py_err;
use crate::sys::link_adaptation::BlerTableGrid;
use pyo3::prelude::*;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(simulate_slots, m)?)
}

type SimResult = (
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
    Vec<i32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
);

/// Runs `num_slots` fused SYS slots across `batch_size` cells in parallel on CPU.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn simulate_slots(
    py: Python<'_>,
    pathloss_ptr: usize,
    interference_ptr: usize,
    rate_ach_ptr: usize,
    bler_table_ptr: usize,
    batch_size: usize,
    num_slots: usize,
    num_ofdm_sym: usize,
    num_freq_res: usize,
    num_ut: usize,
    num_cat: usize,
    num_tables: usize,
    num_mcs: usize,
    num_cbs: usize,
    num_snr: usize,
    snr_db_min: f64,
    snr_db_delta: f64,
    cbs_min: f64,
    cbs_delta: f64,
    pf_beta: f64,
    bs_max_power_dbm: f64,
    guaranteed_power_ratio: f64,
    fairness: f64,
    bler_target: f64,
    delta_up: f64,
    delta_down: f64,
    offset_min: f64,
    offset_max: f64,
    mcs_category: usize,
    mcs_table_index: usize,
    seed: u64,
) -> PyResult<SimResult> {
    let total = batch_size * num_slots * num_ut;
    let n_re = num_ofdm_sym * num_freq_res;
    let grid = BlerTableGrid {
        num_cat,
        num_tables,
        num_mcs,
        num_cbs,
        num_snr,
        snr_db_min,
        snr_db_delta,
        cbs_min,
        cbs_delta,
    };
    let table_len = grid.len();

    // SAFETY: `sionna_rs._ops.sys.sim` passes live contiguous CPU tensors.
    let (pl, interf, rate_ach, bler_table) = unsafe {
        (
            std::slice::from_raw_parts(pathloss_ptr as *const f32, total),
            std::slice::from_raw_parts(interference_ptr as *const f32, total),
            std::slice::from_raw_parts(rate_ach_ptr as *const f32, total * n_re),
            std::slice::from_raw_parts(bler_table_ptr as *const f64, table_len),
        )
    };
    let cfg = SlotSimConfig {
        num_slots,
        num_ofdm_sym,
        num_freq_res,
        num_ut,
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
    };

    let out = py
        .detach(|| ops::simulate_slots(batch_size, pl, interf, rate_ach, bler_table, grid, cfg))
        .map_err(py_err)?;
    Ok((
        out.mcs,
        out.harq,
        out.num_decoded_bits,
        out.num_allocated_re,
        out.tx_power,
        out.sinr_eff,
        out.tbler,
        out.olla_offset,
    ))
}

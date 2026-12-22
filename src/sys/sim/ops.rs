//! Batched multi-slot SYS simulation operation on raw pre-allocated buffers.
//!
//! Parallelized across `batch_size` with `rayon`, writing directly into the
//! caller's pre-allocated output buffers (`[batch_size, num_slots, num_ut]`).

use super::slots::{SlotSimConfig, simulate_slots_batch};
use crate::sys::link_adaptation::BlerTableGrid;
use crate::{Error, Result};
use rayon::prelude::*;

/// Runs `cfg.num_slots` consecutive slots across `batch_size` independent cells
/// in parallel, writing directly into pre-allocated CPU output slices.
#[allow(clippy::too_many_arguments)]
pub fn simulate_slots_into(
    batch_size: usize,
    pathloss: &[f32],
    interference_plus_noise: &[f32],
    rate_achievable: &[f32],
    bler_table: &[f64],
    grid: BlerTableGrid,
    cfg: SlotSimConfig,
    out_mcs: &mut [i32],
    out_harq: &mut [i32],
    out_bits: &mut [i32],
    out_re: &mut [i32],
    out_tx_power: &mut [f32],
    out_sinr_eff: &mut [f32],
    out_tbler: &mut [f32],
    out_olla_offset: &mut [f32],
) -> Result<()> {
    if batch_size == 0 || cfg.num_slots == 0 || cfg.num_ut == 0 {
        return Err(Error::Invalid(
            "batch_size, num_slots, and num_ut must all be positive".into(),
        ));
    }
    let total = batch_size * cfg.num_slots * cfg.num_ut;
    let n_re = cfg.num_ofdm_sym * cfg.num_freq_res;
    if pathloss.len() != total || interference_plus_noise.len() != total {
        return Err(Error::Invalid(
            "pathloss and interference_plus_noise must have shape [batch, num_slots, num_ut]"
                .into(),
        ));
    }
    if rate_achievable.len() != total * n_re {
        return Err(Error::Invalid(
            "rate_achievable must have shape [batch, num_slots, num_ofdm_sym, num_freq_res, num_ut]".into(),
        ));
    }
    if bler_table.len() != grid.len() {
        return Err(Error::Invalid(
            "bler_table length does not match BlerTableGrid".into(),
        ));
    }
    if out_mcs.len() != total
        || out_harq.len() != total
        || out_bits.len() != total
        || out_re.len() != total
        || out_tx_power.len() != total
        || out_sinr_eff.len() != total
        || out_tbler.len() != total
        || out_olla_offset.len() != total
    {
        return Err(Error::Invalid(
            "all output buffers must have shape [batch, num_slots, num_ut]".into(),
        ));
    }

    let batch_stride = cfg.num_slots * cfg.num_ut;
    let rate_stride = batch_stride * n_re;

    out_mcs
        .par_chunks_mut(batch_stride)
        .zip(out_harq.par_chunks_mut(batch_stride))
        .zip(out_bits.par_chunks_mut(batch_stride))
        .zip(out_re.par_chunks_mut(batch_stride))
        .zip(out_tx_power.par_chunks_mut(batch_stride))
        .zip(out_sinr_eff.par_chunks_mut(batch_stride))
        .zip(out_tbler.par_chunks_mut(batch_stride))
        .zip(out_olla_offset.par_chunks_mut(batch_stride))
        .enumerate()
        .for_each(
            |(b, (((((((mcs_b, harq_b), bits_b), re_b), p_b), sinr_b), tbl_b), off_b))| {
                let pl_b: Vec<f64> = pathloss[b * batch_stride..(b + 1) * batch_stride]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let if_b: Vec<f64> = interference_plus_noise
                    [b * batch_stride..(b + 1) * batch_stride]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let ra_b: Vec<f64> = rate_achievable[b * rate_stride..(b + 1) * rate_stride]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                simulate_slots_batch(
                    b, &pl_b, &if_b, &ra_b, bler_table, grid, cfg, mcs_b, harq_b, bits_b, re_b,
                    p_b, sinr_b, tbl_b, off_b,
                );
            },
        );

    Ok(())
}

//! Batched multi-slot SYS simulation operation parallelized with `rayon`.

use super::slots::{SlotSimConfig, SlotSimOutput, simulate_slots_batch};
use crate::sys::link_adaptation::BlerTableGrid;
use crate::{Error, Result};
use rayon::prelude::*;

/// Runs `cfg.num_slots` consecutive slots across `batch_size` independent cells in parallel.
#[allow(clippy::too_many_arguments)]
pub fn simulate_slots(
    batch_size: usize,
    pathloss: &[f32],
    interference_plus_noise: &[f32],
    rate_achievable: &[f32],
    bler_table: &[f64],
    grid: BlerTableGrid,
    cfg: SlotSimConfig,
) -> Result<SlotSimOutput> {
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

    let mut out_mcs = vec![0i32; total];
    let mut out_harq = vec![-1i32; total];
    let mut out_bits = vec![0i32; total];
    let mut out_re = vec![0i32; total];
    let mut out_tx_power = vec![0.0f32; total];
    let mut out_sinr_eff = vec![0.0f32; total];
    let mut out_tbler = vec![0.0f32; total];
    let mut out_olla_offset = vec![0.0f32; total];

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

    Ok(SlotSimOutput {
        mcs: out_mcs,
        harq: out_harq,
        num_decoded_bits: out_bits,
        num_allocated_re: out_re,
        tx_power: out_tx_power,
        sinr_eff: out_sinr_eff,
        tbler: out_tbler,
        olla_offset: out_olla_offset,
    })
}

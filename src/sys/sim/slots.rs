//! Reference single-batch multi-slot SYS simulation loop.
//!
//! Composes the exact reference primitives already validated against Sionna 2.2.1:
//! - [`crate::sys::scheduling::pf_schedule_sumimo_sample`]
//! - [`crate::sys::power_control::downlink_fair_power_control_sample`]
//! - [`crate::sys::link_adaptation::{olla_update_sample, illa_sample, decode_mcs_nr, tb_cb_nr}`]
//! - [`crate::sys::phy_abstraction::{phy_get_bler_sample, BlerGrid, BlerTableShape}`]

use crate::sys::link_adaptation::{
    BlerTableGrid, decode_mcs_nr, illa_sample, olla_update_sample, tb_cb_nr,
};
use crate::sys::phy_abstraction::{BlerGrid, BlerTableShape, phy_get_bler_sample};
use crate::sys::power_control::{FairPowerConfig, downlink_fair_power_control_sample};
use crate::sys::scheduling::pf_schedule_sumimo_sample;

/// Configuration for the macro-fused multi-slot system-level simulation.
#[derive(Clone, Copy, Debug)]
pub struct SlotSimConfig {
    pub num_slots: usize,
    pub num_ofdm_sym: usize,
    pub num_freq_res: usize,
    pub num_ut: usize,
    pub pf_beta: f64,
    pub bs_max_power_dbm: f64,
    pub guaranteed_power_ratio: f64,
    pub fairness: f64,
    pub bler_target: f64,
    pub delta_up: f64,
    pub delta_down: f64,
    pub offset_min: f64,
    pub offset_max: f64,
    pub mcs_category: usize,
    pub mcs_table_index: usize,
    pub seed: u64,
}

/// Per-slot outputs for all batches, laid out `[batch, num_slots, num_ut]`.
#[derive(Clone, Debug)]
pub struct SlotSimOutput {
    pub mcs: Vec<i32>,
    pub harq: Vec<i32>,
    pub num_decoded_bits: Vec<i32>,
    pub num_allocated_re: Vec<i32>,
    pub tx_power: Vec<f32>,
    pub sinr_eff: Vec<f32>,
    pub tbler: Vec<f32>,
    pub olla_offset: Vec<f32>,
}

/// Runs `cfg.num_slots` consecutive slots for a single batch element `batch_idx`.
///
/// Inputs for this batch (row-major):
/// - `pathloss`: `[num_slots, num_ut]` (linear pathloss, `> 0`)
/// - `interference_plus_noise`: `[num_slots, num_ut]` (Watts, `> 0`)
/// - `rate_achievable`: `[num_slots, num_ofdm_sym, num_freq_res, num_ut]`
/// - `bler_table`: flattened `[num_cat, num_tables, num_mcs, num_cbs, num_snr]`
///
/// Output slices all have length `num_slots * num_ut`.
#[allow(clippy::too_many_arguments)]
pub fn simulate_slots_batch(
    batch_idx: usize,
    pathloss: &[f64],
    interference_plus_noise: &[f64],
    rate_achievable: &[f64],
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
) {
    let n_slots = cfg.num_slots;
    let n_ut = cfg.num_ut;
    let n_re = cfg.num_ofdm_sym * cfg.num_freq_res;

    let table_shape = BlerTableShape {
        num_cat: grid.num_cat,
        num_tables: grid.num_tables,
        num_mcs: grid.num_mcs,
        num_cbs: grid.num_cbs,
        num_snr: grid.num_snr,
    };
    let phy_grid = BlerGrid {
        snr_min: grid.snr_db_min,
        snr_delta: grid.snr_db_delta,
        cbs_min: grid.cbs_min,
        cbs_delta: grid.cbs_delta,
    };
    let pc_cfg = FairPowerConfig::default();

    // Persistent cross-slot state per UT.
    let mut rate_last = vec![0.0_f64; n_ut];
    let mut rate_past = vec![1.0_f64; n_ut];
    let mut rate_past_next = vec![0.0_f64; n_ut];
    let mut olla_offset = vec![0.0_f64; n_ut];
    let mut sinr_db_last = vec![0.0_f64; n_ut];
    let mut prev_harq = vec![-1_i32; n_ut];
    let mut prev_sinr_eff = vec![0.0_f64; n_ut];

    // Scratch buffers reused across slots (zero per-slot heap allocation).
    let mut is_sched = vec![0u8; n_re * n_ut];
    let mut pf_metric = vec![0.0_f64; n_re * n_ut];
    let mut alloc_re_f = vec![0.0_f64; n_ut];
    let mut tx_power = vec![0.0_f64; n_ut];
    let mut utility = vec![0.0_f64; n_ut];

    for t in 0..n_slots {
        let slot_off = t * n_ut;
        let pl = &pathloss[slot_off..slot_off + n_ut];
        let interf = &interference_plus_noise[slot_off..slot_off + n_ut];
        let rate_ach = &rate_achievable[t * n_re * n_ut..(t + 1) * n_re * n_ut];

        // 1. Proportional-Fair SU-MIMO scheduler
        pf_schedule_sumimo_sample(
            &rate_last,
            rate_ach,
            &rate_past,
            cfg.pf_beta,
            cfg.num_ofdm_sym,
            cfg.num_freq_res,
            n_ut,
            1,
            &mut is_sched,
            &mut rate_past_next,
            &mut pf_metric,
        );
        rate_past.copy_from_slice(&rate_past_next);

        alloc_re_f.fill(0.0);
        for re in 0..n_re {
            let row = &is_sched[re * n_ut..(re + 1) * n_ut];
            for u in 0..n_ut {
                if row[u] != 0 {
                    alloc_re_f[u] += 1.0;
                }
            }
        }

        // 2. Alpha-fair downlink power control
        downlink_fair_power_control_sample(
            pl,
            interf,
            &alloc_re_f,
            cfg.bs_max_power_dbm,
            cfg.guaranteed_power_ratio,
            cfg.fairness,
            pc_cfg,
            &mut tx_power,
            &mut utility,
        );

        // 3. Per-UT OLLA + ILLA + PHY abstraction + HARQ feedback
        for u in 0..n_ut {
            let n_re_u = alloc_re_f[u] as i32;
            let p_u = tx_power[u];
            // Per-RE transmit power divided by (pathloss * interference_plus_noise).
            let sinr_u = if n_re_u > 0 {
                let p_per_re = p_u / (n_re_u as f64);
                (p_per_re / (pl[u] * interf[u])).max(1e-12)
            } else {
                0.0
            };

            let (new_off, new_sinr_db, sinr_for_mcs) = olla_update_sample(
                olla_offset[u],
                prev_harq[u],
                if t == 0 { sinr_u } else { prev_sinr_eff[u] },
                sinr_db_last[u],
                cfg.delta_up,
                cfg.delta_down,
                cfg.offset_min,
                cfg.offset_max,
            );
            olla_offset[u] = new_off;
            sinr_db_last[u] = new_sinr_db;

            let (mcs_u, _lowest) = illa_sample(
                sinr_for_mcs,
                n_re_u,
                cfg.mcs_category,
                cfg.mcs_table_index,
                bler_table,
                grid,
                cfg.bler_target,
                0,
                false,
                false,
            );

            let (harq_u, bits_u, tbler_u) = if n_re_u > 0 && mcs_u >= 0 {
                if let Some((mod_order, coderate)) = decode_mcs_nr(
                    mcs_u as usize,
                    cfg.mcs_table_index,
                    cfg.mcs_category,
                    false,
                    false,
                ) {
                    let (tb_size, cb_size, num_cb) = tb_cb_nr(mod_order, coderate, n_re_u);
                    let sample_idx = ((batch_idx * n_slots + t) * n_ut + u) as u64;
                    let (_cbler, tbler, harq_opt) = phy_get_bler_sample(
                        mcs_u,
                        cfg.mcs_table_index as i32,
                        cfg.mcs_category as i32,
                        cb_size,
                        num_cb,
                        sinr_u,
                        bler_table,
                        table_shape,
                        phy_grid,
                        Some((cfg.seed, sample_idx)),
                    );
                    let h = harq_opt.unwrap_or(0);
                    let bits = if h == 1 { tb_size } else { 0 };
                    (h, bits, tbler)
                } else {
                    (-1, 0, 1.0)
                }
            } else {
                (-1, 0, 0.0)
            };

            prev_harq[u] = harq_u;
            prev_sinr_eff[u] = sinr_u;
            rate_last[u] = f64::from(bits_u);

            let idx = slot_off + u;
            out_mcs[idx] = mcs_u;
            out_harq[idx] = harq_u;
            out_bits[idx] = bits_u;
            out_re[idx] = n_re_u;
            out_tx_power[idx] = p_u as f32;
            out_sinr_eff[idx] = sinr_u as f32;
            out_tbler[idx] = tbler_u as f32;
            out_olla_offset[idx] = new_off as f32;
        }
    }
}

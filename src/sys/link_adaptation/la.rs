//! Inner-loop and outer-loop link adaptation (ILLA and OLLA).
//!
//! Follows `InnerLoopLinkAdaptation` and `OuterLoopLinkAdaptation` in Sionna 2.2.1's
//! `sionna/sys/link_adaptation.py` and `python/sionna_rs/sys/link_adaptation.py`,
//! using 3GPP TS 38.214 Sections 5.1.3.1, 5.1.3.2, and 6.1.4.1 for 5G NR MCS
//! decoding and transport-block / code-block sizing.

/// Metadata describing the 5-D pre-interpolated BLER table
/// `[num_cat, num_tables, num_mcs, num_cbs, num_snr]`.
///
/// For a 4-D table `[num_cat, num_mcs, num_cbs, num_snr]`, set `num_tables = 1`
/// and pass `mcs_table_index = 1`.
#[derive(Clone, Copy, Debug)]
pub struct BlerTableGrid {
    pub num_cat: usize,
    pub num_tables: usize,
    pub num_mcs: usize,
    pub num_cbs: usize,
    pub num_snr: usize,
    pub snr_db_min: f64,
    pub snr_db_delta: f64,
    pub cbs_min: f64,
    pub cbs_delta: f64,
}

impl BlerTableGrid {
    /// Total number of elements in the flattened BLER table.
    pub fn len(&self) -> usize {
        self.num_cat * self.num_tables * self.num_mcs * self.num_cbs * self.num_snr
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn flat_index(
        &self,
        cat: usize,
        table_idx_0: usize,
        mcs: usize,
        cbs_idx: usize,
        snr_idx: usize,
    ) -> usize {
        ((((cat * self.num_tables + table_idx_0) * self.num_mcs + mcs) * self.num_cbs + cbs_idx)
            * self.num_snr)
            + snr_idx
    }
}

// ---------------------------------------------------------------------------
// 3GPP TS 38.214 MCS tables and transport-block sizing (Sections 5.1.3.1, 5.1.3.2)

/// `[channel_type][table_index - 1][mcs_index]` modulation order (-1 = invalid).
/// `channel_type = 0`: PUSCH with transform precoding; `1`: PDSCH or no transform precoding.
const MOD_ORDERS: [[[i32; 29]; 4]; 2] = [
    [
        [
            1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, -1,
        ],
        [
            1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, -1,
        ],
        [-1; 29],
        [-1; 29],
    ],
    [
        [
            2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
        ],
        [
            2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6, 6, 8, 8, 8, 8, 8, 8, 8, 8, -1,
        ],
        [
            2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6,
        ],
        [
            2, 2, 2, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6, 6, 8, 8, 8, 8, 8, 8, 8, 8, 10, 10, 10, 10,
            -1, -1,
        ],
    ],
];

/// `[channel_type][table_index - 1][mcs_index]` target code rate * 1024 (-1.0 = invalid).
const TARGET_RATES_X1024: [[[f64; 29]; 4]; 2] = [
    [
        [
            240.0, 314.0, 193.0, 251.0, 308.0, 379.0, 449.0, 526.0, 602.0, 679.0, 340.0, 378.0,
            434.0, 490.0, 553.0, 616.0, 658.0, 466.0, 517.0, 567.0, 616.0, 666.0, 719.0, 772.0,
            822.0, 873.0, 910.0, 948.0, -1.0,
        ],
        [
            60.0, 80.0, 100.0, 128.0, 156.0, 198.0, 120.0, 157.0, 193.0, 251.0, 308.0, 379.0,
            449.0, 526.0, 602.0, 679.0, 378.0, 434.0, 490.0, 553.0, 616.0, 658.0, 699.0, 772.0,
            567.0, 616.0, 666.0, 772.0, -1.0,
        ],
        [-1.0; 29],
        [-1.0; 29],
    ],
    [
        [
            120.0, 157.0, 193.0, 251.0, 308.0, 379.0, 449.0, 526.0, 602.0, 679.0, 340.0, 378.0,
            434.0, 490.0, 553.0, 616.0, 658.0, 438.0, 466.0, 517.0, 567.0, 616.0, 666.0, 719.0,
            772.0, 822.0, 873.0, 910.0, 948.0,
        ],
        [
            120.0, 193.0, 308.0, 449.0, 602.0, 378.0, 434.0, 490.0, 553.0, 616.0, 658.0, 466.0,
            517.0, 567.0, 616.0, 666.0, 719.0, 772.0, 822.0, 873.0, 682.5, 711.0, 754.0, 797.0,
            841.0, 885.0, 916.5, 948.0, -1.0,
        ],
        [
            30.0, 40.0, 50.0, 64.0, 78.0, 99.0, 120.0, 157.0, 193.0, 251.0, 308.0, 379.0, 449.0,
            526.0, 602.0, 340.0, 378.0, 434.0, 490.0, 553.0, 616.0, 438.0, 466.0, 517.0, 567.0,
            616.0, 666.0, 719.0, 772.0,
        ],
        [
            120.0, 193.0, 449.0, 378.0, 490.0, 616.0, 466.0, 517.0, 567.0, 616.0, 666.0, 719.0,
            772.0, 822.0, 873.0, 682.5, 711.0, 754.0, 797.0, 841.0, 885.0, 916.5, 948.0, 805.5,
            853.0, 900.5, 948.0, -1.0, -1.0,
        ],
    ],
];

/// 3GPP TS 38.214 Table 5.1.3.2-1.
const TAB51321: [i32; 94] = [
    -1, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168, 176,
    184, 192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384, 408, 432, 456, 480, 504,
    528, 552, 576, 608, 640, 672, 704, 736, 768, 808, 848, 888, 928, 984, 1032, 1064, 1128, 1160,
    1192, 1224, 1256, 1288, 1320, 1352, 1416, 1480, 1544, 1608, 1672, 1736, 1800, 1864, 1928, 2024,
    2088, 2152, 2216, 2280, 2408, 2472, 2536, 2600, 2664, 2728, 2792, 2856, 2976, 3104, 3240, 3368,
    3496, 3624, 3752, 3824,
];

/// Returns `(modulation_order, target_coderate)` for a 5G NR MCS index, or `None` if invalid.
#[inline]
pub(crate) fn decode_mcs_nr(
    mcs_index: usize,
    mcs_table_index: usize,
    mcs_category: usize,
    transform_precoding: bool,
    pi2bpsk: bool,
) -> Option<(i32, f64)> {
    if mcs_index >= 29 || !(1..=4).contains(&mcs_table_index) || mcs_category > 1 {
        return None;
    }
    let is_pusch = mcs_category == 0;
    let channel_type = usize::from(!is_pusch || !transform_precoding);
    let mut mod_order = MOD_ORDERS[channel_type][mcs_table_index - 1][mcs_index];
    if mod_order < 0 {
        return None;
    }
    let mut rate = TARGET_RATES_X1024[channel_type][mcs_table_index - 1][mcs_index];
    let needs_q = channel_type == 0
        && ((mcs_table_index == 1 && mcs_index < 2) || (mcs_table_index == 2 && mcs_index < 6));
    if needs_q {
        let q = if pi2bpsk { 1 } else { 2 };
        mod_order *= q;
        rate /= f64::from(q);
    }
    Some((mod_order, rate / 1024.0))
}

/// Computes `(cb_size, num_cb)` from `(modulation_order, target_coderate, num_coded_bits)`
/// following 3GPP TS 38.214 Section 5.1.3.2.
/// Computes `(tb_size, cb_size, num_cb)` following 3GPP TS 38.214 Section 5.1.3.2.
#[inline]
pub(crate) fn tb_cb_nr(
    modulation_order: i32,
    target_coderate: f64,
    num_allocated_re: i32,
) -> (i32, i32, i32) {
    let coded_bits = (modulation_order * num_allocated_re) as f64;
    let target = target_coderate * coded_bits;

    let n_info_q = if target <= 3824.0 {
        let n_small = (target.max(1.0).log2().floor() - 6.0).max(3.0);
        let pow2 = 2.0_f64.powf(n_small);
        (pow2 * (target / pow2).floor()).max(24.0)
    } else {
        let n_large = (target - 24.0).max(1.0).log2().floor() - 5.0;
        let pow2 = 2.0_f64.powf(n_large);
        (pow2 * ((target - 24.0) / pow2 + 0.5).floor()).max(3840.0)
    };

    let num_cb = if n_info_q <= 3824.0 {
        1
    } else if target_coderate <= 0.25 {
        ((n_info_q + 24.0) / 3816.0).ceil() as i32
    } else if n_info_q > 8424.0 {
        ((n_info_q + 24.0) / 8424.0).ceil() as i32
    } else {
        1
    };

    let tb_size = if n_info_q <= 3824.0 {
        let q_i32 = n_info_q as i32;
        let idx = TAB51321
            .partition_point(|&v| v < q_i32)
            .min(TAB51321.len() - 1);
        TAB51321[idx]
    } else {
        8 * num_cb * ((n_info_q + 24.0) / (8.0 * f64::from(num_cb))).ceil() as i32 - 24
    };

    let tb_crc = if tb_size > 3824 { 24 } else { 16 };
    let cb_crc = if num_cb > 1 { 24 } else { 0 };
    let cb_size = (tb_size + tb_crc) / num_cb + cb_crc;
    (tb_size, cb_size, num_cb)
}

#[inline]
fn cb_size_and_num_cb_nr(
    modulation_order: i32,
    target_coderate: f64,
    num_allocated_re: i32,
) -> (i32, i32) {
    let (_tb_size, cb_size, num_cb) = tb_cb_nr(modulation_order, target_coderate, num_allocated_re);
    (cb_size, num_cb)
}

#[inline]
fn quantize_grid(val: f64, min_val: f64, delta: f64, len: usize) -> usize {
    let idx = ((val - min_val) / delta).round() as isize;
    idx.clamp(0, (len as isize) - 1) as usize
}

// ---------------------------------------------------------------------------
// Inner-loop link adaptation (ILLA)

/// Selects `(mcs_index, lowest_available_mcs)` from pre-evaluated TBLER values
/// `[num_mcs]` for a single user.
///
/// - Highest `mcs` with `tbler <= bler_target` (`+inf` entries are excluded);
/// - Falls back to `lowest_available_mcs` (first `mcs` with `0 <= tbler <= 1`)
///   when no MCS meets `bler_target`;
/// - Returns `(fill_mcs_value, -1)` when `num_allocated_re <= 0`.
pub fn illa_select_from_tbler(
    tbler_per_mcs: &[f64],
    num_allocated_re: i32,
    bler_target: f64,
    fill_mcs_value: i32,
) -> (i32, i32) {
    if num_allocated_re <= 0 {
        return (fill_mcs_value, -1);
    }
    let mut best_mcs: i32 = -1;
    let mut lowest_available: i32 = -1;
    for (m, &tbler) in tbler_per_mcs.iter().enumerate() {
        let m_i32 = m as i32;
        if tbler <= bler_target {
            best_mcs = m_i32;
        }
        if lowest_available == -1 && (0.0..=1.0).contains(&tbler) {
            lowest_available = m_i32;
        }
    }
    let selected = if best_mcs != -1 {
        best_mcs
    } else {
        lowest_available
    };
    (selected, lowest_available)
}

/// Inner-loop link adaptation (ILLA) for a single user.
///
/// Given linear `sinr_eff`, `num_allocated_re`, `mcs_category` (`0`: PUSCH,
/// `1`: PDSCH), 1-based `mcs_table_index`, and the flattened pre-interpolated
/// `bler_table` (`[num_cat, num_tables, num_mcs, num_cbs, num_snr]`), returns
/// `(mcs_index, lowest_available_mcs)` matching `InnerLoopLinkAdaptation`.
#[allow(clippy::too_many_arguments)]
pub fn illa_sample(
    sinr_eff: f64,
    num_allocated_re: i32,
    mcs_category: usize,
    mcs_table_index: usize,
    bler_table: &[f64],
    grid: BlerTableGrid,
    bler_target: f64,
    fill_mcs_value: i32,
    transform_precoding: bool,
    pi2bpsk: bool,
) -> (i32, i32) {
    if num_allocated_re <= 0 {
        return (fill_mcs_value, -1);
    }
    let snr_db = 10.0 * sinr_eff.log10();
    let snr_idx = quantize_grid(snr_db, grid.snr_db_min, grid.snr_db_delta, grid.num_snr);
    let table_idx_0 = mcs_table_index.saturating_sub(1);

    let mut best_mcs: i32 = -1;
    let mut lowest_available: i32 = -1;

    for mcs in 0..grid.num_mcs {
        let tbler = if let Some((mod_order, coderate)) = decode_mcs_nr(
            mcs,
            mcs_table_index,
            mcs_category,
            transform_precoding,
            pi2bpsk,
        ) {
            if mcs_category < grid.num_cat && table_idx_0 < grid.num_tables {
                let (cb_size, num_cb) =
                    cb_size_and_num_cb_nr(mod_order, coderate, num_allocated_re);
                let cbs_idx = quantize_grid(
                    f64::from(cb_size),
                    grid.cbs_min,
                    grid.cbs_delta,
                    grid.num_cbs,
                );
                let bler =
                    bler_table[grid.flat_index(mcs_category, table_idx_0, mcs, cbs_idx, snr_idx)];
                if bler.is_infinite() {
                    bler
                } else {
                    1.0 - (1.0 - bler).powi(num_cb)
                }
            } else {
                f64::INFINITY
            }
        } else {
            f64::INFINITY
        };

        let m_i32 = mcs as i32;
        if tbler <= bler_target {
            best_mcs = m_i32;
        }
        if lowest_available == -1 && (0.0..=1.0).contains(&tbler) {
            lowest_available = m_i32;
        }
    }

    let selected = if best_mcs != -1 {
        best_mcs
    } else {
        lowest_available
    };
    (selected, lowest_available)
}

// ---------------------------------------------------------------------------
// Outer-loop link adaptation (OLLA)

/// Fused OLLA state update for a single user.
///
/// Updates the SINR offset [dB] from HARQ feedback (`1`: ACK -> `-delta_down`,
/// `0`: NACK -> `+delta_up`, `-1`: missing -> unchanged), clamps to
/// `[offset_min, offset_max]`, updates `sinr_eff_db_last` when `sinr_eff > 0`,
/// and returns `(new_offset, new_sinr_eff_db_last, sinr_eff_offset_lin)` where
/// `sinr_eff_offset_lin = 10^((new_sinr_eff_db_last - new_offset) / 10)`.
#[allow(clippy::too_many_arguments)]
pub fn olla_update_sample(
    offset: f64,
    harq_feedback: i32,
    sinr_eff: f64,
    sinr_eff_db_last: f64,
    delta_up: f64,
    delta_down: f64,
    offset_min: f64,
    offset_max: f64,
) -> (f64, f64, f64) {
    let raw_offset = if harq_feedback == 1 {
        offset - delta_down
    } else if harq_feedback == 0 {
        offset + delta_up
    } else {
        offset
    };
    let new_offset = raw_offset.clamp(offset_min, offset_max);
    let new_sinr_db = if sinr_eff > 0.0 {
        10.0 * sinr_eff.log10()
    } else {
        sinr_eff_db_last
    };
    let sinr_eff_lin = 10.0_f64.powf((new_sinr_db - new_offset) / 10.0);
    (new_offset, new_sinr_db, sinr_eff_lin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn olla_update_handles_ack_nack_missing_and_clamping() {
        let delta_up = 1.0;
        let bler_target = 0.1;
        let delta_down = delta_up * bler_target / (1.0 - bler_target);

        // ACK: offset decreases by delta_down, sinr_eff > 0 updates sinr_eff_db_last
        let (off, db_last, lin) =
            olla_update_sample(2.0, 1, 100.0, 10.0, delta_up, delta_down, -20.0, 20.0);
        assert!((off - (2.0 - delta_down)).abs() < 1e-12);
        assert!((db_last - 20.0).abs() < 1e-12);
        assert!((lin - 10.0_f64.powf((db_last - off) / 10.0)).abs() < 1e-12);

        // NACK: offset increases by delta_up and clamps at offset_max
        let (off_hi, db_keep, _) =
            olla_update_sample(19.5, 0, 0.0, 15.0, delta_up, delta_down, -20.0, 20.0);
        assert_eq!(off_hi, 20.0);
        assert_eq!(db_keep, 15.0);

        // Missing (-1): offset unchanged
        let (off_same, _, _) =
            olla_update_sample(-3.0, -1, 0.0, 5.0, delta_up, delta_down, -20.0, 20.0);
        assert_eq!(off_same, -3.0);
    }

    #[test]
    fn illa_select_from_tbler_matches_sionna_rules() {
        // MCS 0 is +inf (missing), MCS 1..=3 meet target, MCS 4 exceeds target.
        let tbler = [f64::INFINITY, 0.01, 0.05, 0.10, 0.25];
        assert_eq!(illa_select_from_tbler(&tbler, 100, 0.10, 0), (3, 1));

        // None meets target -> falls back to lowest available MCS (1).
        let tbler_high = [f64::INFINITY, 0.5, 0.8, 0.99];
        assert_eq!(illa_select_from_tbler(&tbler_high, 100, 0.10, 0), (1, 1));

        // Unscheduled -> (fill_mcs_value, -1).
        assert_eq!(illa_select_from_tbler(&tbler, 0, 0.10, 7), (7, -1));
    }

    #[test]
    fn illa_sample_looks_up_bler_table_and_accounts_for_num_cb() {
        // Synthetic 1-cat, 1-table, 5-mcs, 2-cbs, 3-snr table.
        let grid = BlerTableGrid {
            num_cat: 1,
            num_tables: 1,
            num_mcs: 5,
            num_cbs: 2,
            num_snr: 3,
            snr_db_min: 0.0,
            snr_db_delta: 5.0,
            cbs_min: 24.0,
            cbs_delta: 500.0,
        };
        let mut table = vec![f64::INFINITY; grid.len()];
        // At SNR index 1 (5 dB), MCS 1..=3 have BLER 0.02, 0.08, 0.30 (for all CBS).
        for cbs_i in 0..grid.num_cbs {
            table[grid.flat_index(0, 0, 1, cbs_i, 1)] = 0.02;
            table[grid.flat_index(0, 0, 2, cbs_i, 1)] = 0.08;
            table[grid.flat_index(0, 0, 3, cbs_i, 1)] = 0.30;
        }
        let sinr_5db = 10.0_f64.powf(5.0 / 10.0);
        // Small RE count -> num_cb = 1 -> tbler == bler -> MCS 2 (0.08 <= 0.10), lowest = 1.
        assert_eq!(
            illa_sample(sinr_5db, 200, 0, 1, &table, grid, 0.10, 0, false, false),
            (2, 1)
        );
        // Unscheduled -> (fill_mcs_value, -1).
        assert_eq!(
            illa_sample(sinr_5db, 0, 0, 1, &table, grid, 0.10, 9, false, false),
            (9, -1)
        );
    }
}

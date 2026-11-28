//! Physical-layer abstraction BLER lookup, TB BLER, and optional Philox HARQ.
//!
//! Follows `PHYAbstraction.get_bler` and `PHYAbstraction.forward` in Sionna
//! 2.2.1's `sionna/sys/phy_abstraction.py` (and `python/sionna_rs/sys/phy_abstraction.py`).
//!
//! Given `(mcs_category, mcs_table_index, mcs_index, cb_size, num_cb, sinr_eff)`:
//! 1. Convert linear `sinr_eff` to dB (`10 * log10(sinr_eff)`) and quantize both
//!    `sinr_db` and `cb_size` to the nearest grid point (round-half-to-even,
//!    clamped to `[0, len - 1]`).
//! 2. Look up the code-block BLER `cbler` in `bler_table_interp`, laid out as
//!    `[num_cat, num_tables, num_mcs, num_cbs, num_snr]` (a 4D table without a
//!    table-index axis simply uses `num_tables = 1, mcs_table_index = 1`).
//! 3. Compute transport-block BLER `tbler = 1 - (1 - cbler)^num_cb`, preserving
//!    the `+inf` sentinel for uncalibrated table entries regardless of `num_cb`.
//! 4. Optionally draw HARQ feedback (`0` = NACK, `1` = ACK) from a Philox-4x32-10
//!    uniform sample `u < tbler`.

use crate::Real;
use crate::philox::{philox4x32_10, uniform01};

/// Shape of the interpolated BLER lookup table
/// `[num_cat, num_tables, num_mcs, num_cbs, num_snr]`.
#[derive(Clone, Copy, Debug)]
pub struct BlerTableShape {
    pub num_cat: usize,
    pub num_tables: usize,
    pub num_mcs: usize,
    pub num_cbs: usize,
    pub num_snr: usize,
}

impl BlerTableShape {
    /// Total number of elements in the flat table.
    pub fn len(&self) -> usize {
        self.num_cat * self.num_tables * self.num_mcs * self.num_cbs * self.num_snr
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Uniform grid bounds for SNR [dB] and code-block size (CBS).
#[derive(Clone, Copy, Debug)]
pub struct BlerGrid {
    pub snr_min: f64,
    pub snr_delta: f64,
    pub cbs_min: f64,
    pub cbs_delta: f64,
}

/// Quantize `val` onto a uniform grid `(min, delta)` of length `len`, matching
/// `torch.clamp(torch.round((val - min) / delta).to(int32), 0, len - 1)`.
#[inline]
pub fn grid_index(val: f64, min: f64, delta: f64, len: usize) -> usize {
    if len <= 1 || !val.is_finite() {
        return if val.is_sign_positive() && len > 1 {
            len - 1
        } else {
            0
        };
    }
    let scaled = ((val - min) / delta).round_ties_even();
    let max_idx = (len - 1) as f64;
    scaled.clamp(0.0, max_idx) as usize
}

/// Transport-block BLER from code-block BLER `cbler` and `num_cb` code blocks,
/// preserving `+inf` for missing table entries.
#[inline]
pub fn tb_bler(cbler: f64, num_cb: i32) -> f64 {
    if cbler.is_infinite() {
        return cbler;
    }
    let n = f64::from(num_cb.max(0));
    1.0 - (1.0 - cbler).powf(n)
}

/// Bernoulli HARQ feedback from Philox-4x32-10: `0` (NACK) if `u < tbler`,
/// else `1` (ACK). Matches `PHYAbstraction.forward`.
#[inline]
pub fn harq_feedback(tbler: f64, seed: u64, index: u64) -> i32 {
    let ctr = [index as u32, (index >> 32) as u32, 0, 0];
    let key = [seed as u32, (seed >> 32) as u32];
    let u = f64::from(uniform01(philox4x32_10(ctr, key)[0]));
    if u < tbler { 0 } else { 1 }
}

/// Reference single-sample BLER lookup, TB BLER, and optional Philox HARQ.
///
/// - `mcs_table_index` is 1-based (as in 3GPP TS 38.214 and Sionna); pass `1`
///   when `table_shape.num_tables == 1`.
/// - `sinr_eff` is linear (not dB); values `<= 0` map to SNR index `0`.
/// - `seed` is `Some((seed, sample_index))` to also draw HARQ feedback.
#[allow(clippy::too_many_arguments)]
pub fn phy_get_bler_sample<T: Real>(
    mcs_index: i32,
    mcs_table_index: i32,
    mcs_category: i32,
    cb_size: i32,
    num_cb: i32,
    sinr_eff: f64,
    bler_table_interp: &[T],
    table_shape: BlerTableShape,
    grid: BlerGrid,
    seed: Option<(u64, u64)>,
) -> (f64, f64, Option<i32>) {
    debug_assert_eq!(bler_table_interp.len(), table_shape.len());

    let snr_idx = if sinr_eff <= 0.0 {
        0
    } else {
        let snr_db = 10.0 * sinr_eff.log10();
        grid_index(snr_db, grid.snr_min, grid.snr_delta, table_shape.num_snr)
    };
    let cbs_idx = grid_index(
        f64::from(cb_size),
        grid.cbs_min,
        grid.cbs_delta,
        table_shape.num_cbs,
    );

    let cat = mcs_category.clamp(0, table_shape.num_cat as i32 - 1) as usize;
    let tbl = (mcs_table_index - 1).clamp(0, table_shape.num_tables as i32 - 1) as usize;
    let mcs = mcs_index.clamp(0, table_shape.num_mcs as i32 - 1) as usize;

    let flat_idx = ((((cat * table_shape.num_tables + tbl) * table_shape.num_mcs + mcs)
        * table_shape.num_cbs
        + cbs_idx)
        * table_shape.num_snr)
        + snr_idx;
    let cbler = bler_table_interp[flat_idx].to_f64();
    let tbler = tb_bler(cbler, num_cb);
    let harq = seed.map(|(s, idx)| harq_feedback(tbler, s, idx));
    (cbler, tbler, harq)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_table() -> (Vec<f64>, BlerTableShape, BlerGrid) {
        // Shape: [2 cats, 2 tables, 3 mcs, 4 cbs, 5 snr]
        let shape = BlerTableShape {
            num_cat: 2,
            num_tables: 2,
            num_mcs: 3,
            num_cbs: 4,
            num_snr: 5,
        };
        let grid = BlerGrid {
            snr_min: -5.0,
            snr_delta: 5.0,
            cbs_min: 100.0,
            cbs_delta: 100.0,
        };
        let mut table = vec![0.0; shape.len()];
        for cat in 0..shape.num_cat {
            for tbl in 0..shape.num_tables {
                for mcs in 0..shape.num_mcs {
                    for cbs in 0..shape.num_cbs {
                        for snr in 0..shape.num_snr {
                            let idx = ((((cat * shape.num_tables + tbl) * shape.num_mcs + mcs)
                                * shape.num_cbs
                                + cbs)
                                * shape.num_snr)
                                + snr;
                            // Monotonically decreasing BLER with SNR, distinct per (cat, tbl, mcs, cbs).
                            let base = 0.05 * (cat + 1) as f64
                                + 0.02 * tbl as f64
                                + 0.03 * mcs as f64
                                + 0.01 * cbs as f64;
                            let val = (1.0 - 0.2 * snr as f64 - base).clamp(0.0, 1.0);
                            table[idx] = val;
                        }
                    }
                }
            }
        }
        // Mark (cat=1, tbl=1, mcs=2, *, *) as uncalibrated (+inf).
        for cbs in 0..shape.num_cbs {
            for snr in 0..shape.num_snr {
                let idx = ((((shape.num_tables + 1) * shape.num_mcs + 2) * shape.num_cbs + cbs)
                    * shape.num_snr)
                    + snr;
                table[idx] = f64::INFINITY;
            }
        }
        (table, shape, grid)
    }

    #[test]
    fn grid_index_rounds_to_even_and_clamps() {
        assert_eq!(grid_index(-10.0, -5.0, 5.0, 5), 0);
        assert_eq!(grid_index(-5.0, -5.0, 5.0, 5), 0);
        assert_eq!(grid_index(0.0, -5.0, 5.0, 5), 1);
        // Exact half-way points: 0.5 -> 0 (even), 1.5 -> 2 (even), 2.5 -> 2 (even).
        assert_eq!(grid_index(-2.5, -5.0, 5.0, 5), 0);
        assert_eq!(grid_index(2.5, -5.0, 5.0, 5), 2);
        assert_eq!(grid_index(7.5, -5.0, 5.0, 5), 2);
        assert_eq!(grid_index(100.0, -5.0, 5.0, 5), 4);
        assert_eq!(grid_index(f64::NEG_INFINITY, -5.0, 5.0, 5), 0);
        assert_eq!(grid_index(f64::INFINITY, -5.0, 5.0, 5), 4);
    }

    #[test]
    fn lookup_and_tbler_match_formula() {
        let (table, shape, grid) = sample_table();
        // sinr_eff = 10^(5/10) = sqrt(10) -> snr_db = 5.0 -> snr_idx = 2
        // cb_size = 220 -> cbs_idx = round((220-100)/100) = 1
        let sinr_eff = 10.0_f64.powf(0.5);
        let (cbler, tbler, harq) =
            phy_get_bler_sample(1, 2, 0, 220, 4, sinr_eff, &table, shape, grid, None);
        let expected_cbler = (1.0_f64 - 0.4 - (0.05 + 0.02 + 0.03 + 0.01)).clamp(0.0, 1.0);
        let expected_tbler = 1.0 - (1.0 - expected_cbler).powi(4);
        assert!((cbler - expected_cbler).abs() < 1e-12);
        assert!((tbler - expected_tbler).abs() < 1e-12);
        assert!(harq.is_none());
    }

    #[test]
    fn nonpositive_sinr_clamps_to_first_snr_bin() {
        let (table, shape, grid) = sample_table();
        let (c0, _, _) = phy_get_bler_sample(0, 1, 0, 100, 1, 0.0, &table, shape, grid, None);
        let (cn, _, _) = phy_get_bler_sample(0, 1, 0, 100, 1, -2.0, &table, shape, grid, None);
        assert_eq!(c0, table[0]);
        assert_eq!(cn, table[0]);
    }

    #[test]
    fn missing_table_row_preserves_inf_and_nacks() {
        let (table, shape, grid) = sample_table();
        for num_cb in [0, 1, 2, 5] {
            let (cbler, tbler, harq) = phy_get_bler_sample(
                2,
                2,
                1,
                100,
                num_cb,
                10.0,
                &table,
                shape,
                grid,
                Some((42, num_cb as u64)),
            );
            assert!(cbler.is_infinite() && cbler.is_sign_positive());
            assert!(tbler.is_infinite() && tbler.is_sign_positive());
            assert_eq!(harq, Some(0));
        }
    }

    #[test]
    fn philox_harq_empirical_rate_matches_tbler() {
        let (table, shape, grid) = sample_table();
        let sinr_eff = 10.0_f64.powf(0.5); // snr_idx = 2
        let (_, tbler, _) =
            phy_get_bler_sample(0, 1, 0, 100, 2, sinr_eff, &table, shape, grid, None);
        let n = 20_000u64;
        let mut nacks = 0u64;
        for i in 0..n {
            let (_, _, h) =
                phy_get_bler_sample(0, 1, 0, 100, 2, sinr_eff, &table, shape, grid, Some((7, i)));
            if h == Some(0) {
                nacks += 1;
            }
        }
        let emp = nacks as f64 / n as f64;
        assert!((emp - tbler).abs() < 0.02, "emp={emp}, tbler={tbler}");
    }
}

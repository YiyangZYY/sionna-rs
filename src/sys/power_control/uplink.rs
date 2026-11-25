//! Open-loop uplink transmit power control (3GPP TS 38.213 Section 7.1.1).
//!
//! Follows `open_loop_uplink_power_control` in Sionna 2.2.1's
//! `sionna/sys/power_control.py` and `python/sionna_rs/sys/power_control.py`.
//!
//! For each user with `num_rb = ceil(num_allocated_subcarriers / 12)` PRBs:
//!
//!   P_UL [dBm] = min(P_max, P_0 + alpha * PL_dB + 10 * log10(num_rb))
//!   P_UL [W]   = 10^((P_UL [dBm] - 30) / 10)   if num_rb > 0 else 0

/// Computes the uplink transmit power [W] for a single user given its PRB count.
///
/// - `pathloss`: linear pathloss (> 0)
/// - `num_rb`: allocated PRBs (>= 0; `0.0` yields `0.0` W)
/// - `alpha`: pathloss compensation factor in `[0, 1]`
/// - `p0_dbm`: target received power per PRB [dBm]
/// - `ut_max_power_dbm`: maximum UT transmit power [dBm]
pub fn open_loop_uplink_power_control_ut(
    pathloss: f64,
    num_rb: f64,
    alpha: f64,
    p0_dbm: f64,
    ut_max_power_dbm: f64,
) -> f64 {
    if num_rb <= 0.0 {
        return 0.0;
    }
    let pathloss_db = 10.0 * pathloss.log10();
    let rb_db = 10.0 * num_rb.log10();
    let p_ul_dbm = (p0_dbm + alpha * pathloss_db + rb_db).min(ut_max_power_dbm);
    10.0_f64.powf((p_ul_dbm - 30.0) / 10.0)
}

/// Computes open-loop uplink transmit power [W] for a slice of users.
///
/// Converts `num_allocated_subcarriers` to PRBs via `ceil(sc / 12)` (12
/// subcarriers per PRB).
pub fn open_loop_uplink_power_control(
    pathloss: &[f64],
    num_allocated_subcarriers: &[i32],
    alpha: &[f64],
    p0_dbm: &[f64],
    ut_max_power_dbm: &[f64],
) -> Vec<f64> {
    let n = pathloss.len();
    assert_eq!(num_allocated_subcarriers.len(), n);
    assert_eq!(alpha.len(), n);
    assert_eq!(p0_dbm.len(), n);
    assert_eq!(ut_max_power_dbm.len(), n);

    (0..n)
        .map(|i| {
            let sc = num_allocated_subcarriers[i];
            let num_rb = if sc > 0 { ((sc + 11) / 12) as f64 } else { 0.0 };
            open_loop_uplink_power_control_ut(
                pathloss[i],
                num_rb,
                alpha[i],
                p0_dbm[i],
                ut_max_power_dbm[i],
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db_to_lin(db: f64) -> f64 {
        10.0_f64.powf(db / 10.0)
    }

    fn dbm_to_watt(dbm: f64) -> f64 {
        10.0_f64.powf((dbm - 30.0) / 10.0)
    }

    #[test]
    fn matches_3gpp_formula_and_clamping() {
        // PL = 100 dB, 24 subcarriers -> 2 PRBs, alpha = 0.8, p0 = -90 dBm, p_max = 26 dBm
        // P_UL = -90 + 0.8 * 100 + 10*log10(2) = -10 + 3.0103 = -6.9897 dBm
        let pl = [db_to_lin(100.0), db_to_lin(140.0), db_to_lin(100.0)];
        let sc = [24, 13, 0]; // 2 PRBs, 2 PRBs (ceil(13/12)), 0 PRBs
        let alpha = [0.8, 1.0, 1.0];
        let p0 = [-90.0, -90.0, -90.0];
        let pmax = [26.0, 26.0, 26.0];

        let out = open_loop_uplink_power_control(&pl, &sc, &alpha, &p0, &pmax);

        let exp0 = dbm_to_watt(-90.0 + 80.0 + 10.0 * 2.0_f64.log10());
        let exp1 = dbm_to_watt(26.0); // -90 + 140 + 3.01 = 53.01 dBm -> clamped to 26 dBm
        assert!((out[0] - exp0).abs() < 1e-12);
        assert!((out[1] - exp1).abs() < 1e-12);
        assert_eq!(out[2], 0.0);
    }

    #[test]
    fn negative_or_zero_rb_yields_zero_power() {
        assert_eq!(
            open_loop_uplink_power_control_ut(1e10, 0.0, 1.0, -90.0, 26.0),
            0.0
        );
        assert_eq!(
            open_loop_uplink_power_control_ut(1e10, -1.0, 1.0, -90.0, 26.0),
            0.0
        );
    }
}

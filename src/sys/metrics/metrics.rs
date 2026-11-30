//! System-level link-budget and interference-geometry metrics.
//!
//! Follows `serving_indices`, `geometry_sir_db`, and `geometry_sinr_db` in
//! Sionna 2.2.1's `sionna/sys/metrics.py` (and `python/sionna_rs/sys/metrics.py`),
//! implementing the 3GPP TR 38.901 Section 7.8 log-domain geometry SIR/SINR.
//!
//! For each UT with received powers `rx_power_dbm` (`[num_bs]`) and optional
//! thermal noise power `noise_power_dbm` (`None` or `-inf` for SIR):
//! 1. Serving BS is `argmax(rx_power_dbm)` (first index breaks ties).
//! 2. Relative powers in nepers are `(rx_b - rx_serving) * (ln(10) / 10)` for
//!    all `b != serving` (plus `(noise - rx_serving) * (ln(10) / 10)` if finite).
//! 3. Geometry SIR/SINR [dB] is `-(10 / ln(10)) * logsumexp(relative_powers)`.

use std::f64::consts::LN_10;

pub const DB_TO_NEPER: f64 = LN_10 / 10.0;
pub const NEPER_TO_DB: f64 = 10.0 / LN_10;

/// Fused serving-BS selection and geometry SIR/SINR [dB] for one UT.
///
/// - `rx_power_dbm`: received power [dBm] from each BS (`num_bs >= 1`).
/// - `noise_power_dbm`: `Some(n)` for SINR, or `None` / `Some(-inf)` for SIR.
/// - Returns `(serving_idx, sir_or_sinr_db)`.
pub fn geometry_sinr_sample(rx_power_dbm: &[f64], noise_power_dbm: Option<f64>) -> (i32, f64) {
    assert!(!rx_power_dbm.is_empty(), "num_bs must be at least 1");

    // 1. Serving BS: argmax with first-index tie breaking.
    let mut serving = 0usize;
    let mut best_rx = rx_power_dbm[0];
    for (b, &rx) in rx_power_dbm.iter().enumerate().skip(1) {
        if rx > best_rx {
            best_rx = rx;
            serving = b;
        }
    }

    let noise_rel = noise_power_dbm.and_then(|n| {
        if n == f64::NEG_INFINITY {
            None
        } else {
            Some((n - best_rx) * DB_TO_NEPER)
        }
    });

    // 2. Maximum relative power in nepers over all non-serving BSs (+ noise).
    let mut max_rel = noise_rel.unwrap_or(f64::NEG_INFINITY);
    for (b, &rx) in rx_power_dbm.iter().enumerate() {
        if b != serving {
            let rel = (rx - best_rx) * DB_TO_NEPER;
            if rel > max_rel {
                max_rel = rel;
            }
        }
    }

    if max_rel == f64::NEG_INFINITY {
        return (serving as i32, f64::INFINITY);
    }

    // 3. Log-sum-exp of all interfering BSs (+ noise) relative to serving power.
    let mut sum_exp = match noise_rel {
        Some(nr) => (nr - max_rel).exp(),
        None => 0.0,
    };
    for (b, &rx) in rx_power_dbm.iter().enumerate() {
        if b != serving {
            let rel = (rx - best_rx) * DB_TO_NEPER;
            sum_exp += (rel - max_rel).exp();
        }
    }

    let log_denom = max_rel + sum_exp.ln();
    (serving as i32, -NEPER_TO_DB * log_denom)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_power_sir_matches_analytic() {
        // Two equal-power BSs: SIR = 0 dB, first index wins tie.
        let (srv, sir) = geometry_sinr_sample(&[-80.0, -80.0], None);
        assert_eq!(srv, 0);
        assert!(sir.abs() < 1e-12, "sir={sir}");

        // Three equal-power BSs: SIR = -10 log10(2) dB.
        let (srv, sir) = geometry_sinr_sample(&[-90.0, -90.0, -90.0], Some(f64::NEG_INFINITY));
        assert_eq!(srv, 0);
        let expected = -10.0 * 2.0_f64.log10();
        assert!(
            (sir - expected).abs() < 1e-12,
            "sir={sir}, expected={expected}"
        );
    }

    #[test]
    fn sir_is_invariant_to_large_common_offsets() {
        let base = [-95.0, -82.5, -101.0, -88.0];
        let (s0, sir0) = geometry_sinr_sample(&base, None);
        assert_eq!(s0, 1);

        let shifted: Vec<f64> = base.iter().map(|&v| v + 1.0e5).collect();
        let (s1, sir1) = geometry_sinr_sample(&shifted, None);
        assert_eq!(s1, 1);
        assert!((sir0 - sir1).abs() < 1e-10, "sir0={sir0}, sir1={sir1}");
    }

    #[test]
    fn single_bs_and_noise_cases() {
        let (srv, sir) = geometry_sinr_sample(&[-75.0], None);
        assert_eq!(srv, 0);
        assert!(sir.is_infinite() && sir.is_sign_positive());

        let (srv, snr) = geometry_sinr_sample(&[-75.0], Some(-100.0));
        assert_eq!(srv, 0);
        assert!((snr - 25.0).abs() < 1e-12, "snr={snr}");
    }

    #[test]
    fn sinr_matches_linear_ratio_formula() {
        let rx = [-92.0, -78.0, -85.0, -95.0];
        let noise_dbm = -174.0 + 10.0 * 20e6_f64.log10() + 7.0;
        let (srv, sinr) = geometry_sinr_sample(&rx, Some(noise_dbm));
        assert_eq!(srv, 1);

        let to_lin = |dbm: f64| 10.0_f64.powf(dbm / 10.0);
        let desired = to_lin(rx[1]);
        let denom = to_lin(rx[0]) + to_lin(rx[2]) + to_lin(rx[3]) + to_lin(noise_dbm);
        let expected = 10.0 * (desired / denom).log10();
        assert!(
            (sinr - expected).abs() < 1e-12,
            "sinr={sinr}, expected={expected}"
        );
    }
}

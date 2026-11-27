//! Exponential Effective SINR Mapping (EESM) reference implementation.
//!
//! Follows `EESM` in `python/sionna_rs/sys/effective_sinr.py` and Sionna 2.2.1's
//! `sionna/sys/effective_sinr.py`:
//!
//! For the set `R` of active (`sinr > 0`) resource elements in a flat slice:
//!
//! `sinr_eff = clamp(-beta * ln((1 / |R|) * sum_{r in R} exp(-sinr[r] / beta)), sinr_eff_min, sinr_eff_max)`
//!
//! If there are no active elements (`|R| == 0`), returns `0.0` (below the clamp
//! floor, matching Sionna).

/// Computes EESM effective SINR over a single flat `[num_re]` slice.
pub fn eesm_sample(sinr: &[f64], beta: f64, sinr_eff_min: f64, sinr_eff_max: f64) -> f64 {
    let mut sum_exp = 0.0;
    let mut count = 0usize;

    for &s in sinr {
        if s > 0.0 {
            sum_exp += (-s / beta).exp();
            count += 1;
        }
    }

    if count == 0 {
        return 0.0;
    }

    let mean_exp = sum_exp / (count as f64);
    let raw = -beta * mean_exp.ln();
    raw.clamp(sinr_eff_min, sinr_eff_max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_active_sinr_returns_itself() {
        let sinr = [4.5; 16];
        let eff = eesm_sample(&sinr, 1.5, 1e-3, 1e3);
        assert!((eff - 4.5).abs() < 1e-12, "{eff}");
    }

    #[test]
    fn ignores_non_positive_elements() {
        let active = [1.0, 2.0, 5.0];
        let with_inactive = [0.0, 1.0, -3.0, 2.0, 0.0, 5.0];
        let a = eesm_sample(&active, 2.0, 1e-3, 1e3);
        let b = eesm_sample(&with_inactive, 2.0, 1e-3, 1e3);
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }

    #[test]
    fn no_active_elements_returns_zero() {
        assert_eq!(eesm_sample(&[], 1.5, 1e-3, 1e3), 0.0);
        assert_eq!(eesm_sample(&[0.0, 0.0, -1.0], 1.5, 1e-3, 1e3), 0.0);
    }

    #[test]
    fn clamps_to_min_and_max_including_underflow() {
        // Very small positive SINR below sinr_eff_min -> clamped to min.
        let low = eesm_sample(&[1e-6, 2e-6], 1.0, 1e-3, 1e3);
        assert_eq!(low, 1e-3);

        // Very large SINR above sinr_eff_max (and underflowing exp) -> clamped to max.
        let high = eesm_sample(&[1e6, 2e6], 1.0, 1e-3, 1e3);
        assert_eq!(high, 1e3);
    }

    #[test]
    fn matches_closed_form_formula() {
        let sinr = [0.5, 2.5, 0.0, 4.0];
        let beta = 1.75;
        let expected = -beta
            * (((-0.5_f64 / beta).exp() + (-2.5_f64 / beta).exp() + (-4.0_f64 / beta).exp()) / 3.0)
                .ln();
        let got = eesm_sample(&sinr, beta, 1e-3, 1e3);
        assert!((got - expected).abs() < 1e-12, "{got} vs {expected}");
    }
}

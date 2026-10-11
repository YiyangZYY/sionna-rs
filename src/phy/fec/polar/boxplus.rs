//! Boxplus: the LLR of the XOR of two bits, from the LLRs of the bits,
//!
//! ```text
//!     x [+] y = ln((1 + e^(x + y)) / (e^x + e^y))
//! ```
//!
//! It is the `f` step of every polar decoder: the left half of a node sees the
//! XOR of its two inputs (Arikan, "Channel polarization", 2009).
//!
//! Sionna 2.2.1 (`sionna/phy/fec/polar/decoding.py`) writes it in two ways that
//! are equal in exact arithmetic but round differently, so both are here and
//! each decoder uses the one Sionna does:
//! - [`boxplus`], the formula above (`PolarSCDecoder`, `PolarBPDecoder`);
//! - [`boxplus_min`], the min-sum value plus two correction terms
//!   (`PolarSCLDecoder`), which loses no precision when both inputs are large.
//!
//! Both clip their inputs to +-llr_max first, as Sionna does.

/// `ln(1 + e^x)`, computed so that it neither overflows nor loses small values.
pub fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// `x [+] y` by the formula, on inputs clipped to +-llr_max.
pub fn boxplus(x: f64, y: f64, llr_max: f64) -> f64 {
    let (x, y) = (x.clamp(-llr_max, llr_max), y.clamp(-llr_max, llr_max));
    (1.0 + (x + y).exp()).ln() - (x.exp() + y.exp()).ln()
}

/// `x [+] y` as `sign(x) sign(y) min(|x|, |y|)` plus its correction terms, on
/// inputs clipped to +-llr_max.
pub fn boxplus_min(x: f64, y: f64, llr_max: f64) -> f64 {
    let (x, y) = (x.clamp(-llr_max, llr_max), y.clamp(-llr_max, llr_max));
    // NOTE: `signum` of 0 is 1, not 0, but then the min is 0 anyway.
    x.signum() * y.signum() * x.abs().min(y.abs()) + softplus(-(x + y).abs())
        - softplus(-(x - y).abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_forms_agree() {
        for (x, y) in [
            (0.3, -1.2),
            (5.0, 4.0),
            (-7.5, -0.01),
            (0.0, 2.0),
            (25.0, -40.0),
        ] {
            let (a, b) = (boxplus(x, y, 30.0), boxplus_min(x, y, 30.0));
            assert!((a - b).abs() < 1e-12, "{x} {y}: {a} {b}");
        }
    }

    #[test]
    fn the_sign_is_the_product_of_signs_and_the_size_below_the_smaller() {
        let z = boxplus(2.0, -3.0, 30.0);
        assert!(z < 0.0 && z.abs() < 2.0);
        assert_eq!(boxplus(0.0, 5.0, 30.0), 0.0); // a coin flip XOR anything
    }

    #[test]
    fn inputs_are_clipped() {
        assert_eq!(boxplus(50.0, 50.0, 30.0), boxplus(30.0, 30.0, 30.0));
        assert_eq!(
            boxplus_min(-50.0, 50.0, 30.0),
            boxplus_min(-30.0, 30.0, 30.0)
        );
    }

    #[test]
    fn softplus_is_stable_at_both_ends() {
        assert_eq!(softplus(-800.0), 0.0);
        assert_eq!(softplus(800.0), 800.0);
        assert!((softplus(0.0) - 2f64.ln()).abs() < 1e-15);
    }
}

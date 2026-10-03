//! LLRs from received symbols: the demapper, written to be read next to the
//! formula.
//!
//! Follows `Demapper` and `SymbolLogits2LLRs` in Sionna 2.2.1's
//! `sionna/phy/mapping.py`, without prior knowledge on the bits.
//!
//! For a received symbol `y` with noise variance `no`, the exponent of
//! constellation point `c` is
//!
//! ```text
//!     z(c) = -|y - c|^2 / no
//! ```
//!
//! and the LLR of bit `i` is a log-sum-exp over the points whose `i`th label
//! bit is 1, minus the same over those whose bit is 0:
//!
//! ```text
//!     LLR(i) = ln( sum_{c: bit i = 1} e^{z(c)} ) - ln( sum_{c: bit i = 0} e^{z(c)} )
//! ```
//!
//! The "maxlog" method replaces each sum by its largest term.
//!
//! Notable rules:
//! - Sionna defines the LLR as ln(Pr(b=1) / Pr(b=0)), the opposite sign of many
//!   textbooks, so that an LLR is a logit.
//! - bit `i` of point `m`'s label is bit `i` of `m` in binary, most significant
//!   first, as in Sionna's `_compute_binary_labels`. Any constellation of
//!   `2^num_bits` points works, QAM, PAM or custom.
//! - Sionna clamps `no` to the smallest normal float before dividing. That is
//!   done by the caller; here `no` must be positive.

/// How the sums over constellation points are computed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Method {
    /// The exact a-posteriori probability: a log-sum-exp over each set.
    App,
    /// Keep only the largest term of each sum.
    MaxLog,
}

/// Bit `i` of `point`'s label, with `num_bits` bits, most significant first.
pub fn label_bit(point: usize, i: usize, num_bits: usize) -> bool {
    (point >> (num_bits - 1 - i)) & 1 == 1
}

/// `ln(sum(exp(x)))`, shifted by the largest term so nothing overflows and
/// large negative exponents do not all underflow to zero.
pub(super) fn log_sum_exp(xs: impl Iterator<Item = f64> + Clone) -> f64 {
    let max = xs.clone().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return max;
    }
    max + xs.map(|x| (x - max).exp()).sum::<f64>().ln()
}

/// The exponents `z(c) = -|y - c|^2 / no` for every constellation point.
pub(super) fn exponents(y: (f64, f64), no: f64, points: &[(f64, f64)]) -> Vec<f64> {
    debug_assert!(no > 0.0, "the caller clamps the noise variance");
    points
        .iter()
        .map(|&(pr, pi)| {
            let (dr, di) = (y.0 - pr, y.1 - pi);
            -(dr * dr + di * di) / no
        })
        .collect()
}

/// The LLRs of one received symbol, bit 0 first, written into `llr`
/// (`num_bits` values).
///
/// `points` is the constellation as (real, imaginary) pairs, `2^num_bits` of
/// them; `no` is this symbol's noise variance.
pub fn demap_symbol(
    y: (f64, f64),
    no: f64,
    points: &[(f64, f64)],
    method: Method,
    llr: &mut [f64],
) {
    let num_bits = llr.len();
    assert_eq!(points.len(), 1 << num_bits, "2^num_bits points");
    let z = exponents(y, no, points);

    for (i, llr_i) in llr.iter_mut().enumerate() {
        // The exponents of the points whose bit i is `bit`.
        let set = |bit: bool| {
            (0..points.len())
                .filter(move |&m| label_bit(m, i, num_bits) == bit)
                .map(|m| z[m])
        };
        let combine = |bit: bool| match method {
            Method::App => log_sum_exp(set(bit)),
            Method::MaxLog => set(bit).fold(f64::NEG_INFINITY, f64::max),
        };
        *llr_i = combine(true) - combine(false);
    }
}

/// LLRs for a batch of symbols: `[n, num_bits]`, flattened, bit 0 first.
///
/// `y` holds `n` symbols as (real, imaginary) pairs and `no` one noise variance
/// per symbol.
pub fn demap(y: &[(f64, f64)], no: &[f64], points: &[(f64, f64)], method: Method) -> Vec<f64> {
    assert_eq!(y.len(), no.len(), "one noise variance per symbol");
    let num_bits = points.len().trailing_zeros() as usize;

    let mut llr = vec![0.0; y.len() * num_bits];
    for (k, llr_k) in llr.chunks_mut(num_bits).enumerate() {
        demap_symbol(y[k], no[k], points, method, llr_k);
    }
    llr
}

#[cfg(test)]
mod tests {
    use super::*;

    /// QPSK as Sionna's `qam(2)` builds it: bit 0 picks the sign of the real
    /// part, bit 1 that of the imaginary part, 0 meaning positive.
    pub(crate) fn qpsk() -> Vec<(f64, f64)> {
        let a = std::f64::consts::FRAC_1_SQRT_2;
        vec![(a, a), (a, -a), (-a, a), (-a, -a)]
    }

    #[test]
    fn label_bits_are_most_significant_first() {
        // 0b10 with 2 bits: bit 0 is 1, bit 1 is 0.
        assert!(label_bit(2, 0, 2));
        assert!(!label_bit(2, 1, 2));
    }

    #[test]
    fn qpsk_matches_the_closed_form() {
        // For QPSK both methods give LLR = -4 a y / no per dimension: each set
        // has one point per dimension once the other dimension cancels.
        let a = std::f64::consts::FRAC_1_SQRT_2;
        let (y, no) = ((0.3, -0.8), 0.5);
        for method in [Method::App, Method::MaxLog] {
            let llr = demap(&[y], &[no], &qpsk(), method);
            assert!((llr[0] - -4.0 * a * y.0 / no).abs() < 1e-12, "{method:?}");
            assert!((llr[1] - -4.0 * a * y.1 / no).abs() < 1e-12, "{method:?}");
        }
    }

    #[test]
    fn tiny_noise_does_not_underflow() {
        // Every exponent is around -1e4: a plain sum of exps would be 0 / 0.
        let llr = demap(&[(0.7, 0.7)], &[1e-4], &qpsk(), Method::App);
        assert!(llr.iter().all(|l| l.is_finite()), "{llr:?}");
    }
}

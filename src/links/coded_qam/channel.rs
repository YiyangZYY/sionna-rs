//! Fused QAM mapper + Philox AWGN + demapper: the reference version.
//!
//! For each symbol `s`:
//! 1. Reads `K` coded bits (MSB first) to pick constellation point `x = points[idx]`;
//! 2. Draws `n ~ CN(0, 1)` from `philox::complex_normal(seed, offset + s)` and
//!    forms `y = x + sqrt(no) * n`;
//! 3. Computes the `K` bit logits `ln(Pr(b=1|y) / Pr(b=0|y))` with either exact
//!    APP or max-log demapping (matching `src/phy/mapping/demap.rs`).

use crate::philox::complex_normal;
use crate::phy::mapping::{Method, demap_symbol};

/// Maps `bits` (`[num_symbols * k]`, 0 or 1), adds complex AWGN of variance
/// `no` keyed by `(seed, offset)`, and demaps into `llr` (`[num_symbols * k]`).
#[allow(clippy::too_many_arguments)]
pub fn map_awgn_demap(
    bits: &[u8],
    points: &[(f64, f64)],
    k: usize,
    no: f64,
    seed: u64,
    offset: u64,
    method: Method,
    llr: &mut [f64],
) {
    assert!(k >= 1 && points.len() == (1 << k));
    assert!(bits.len().is_multiple_of(k) && llr.len() == bits.len());
    let num_symbols = bits.len() / k;
    let sigma = (no.max(0.0) as f32).sqrt();
    let no_clamped = no.max(1e-7);

    for s in 0..num_symbols {
        let mut idx = 0usize;
        for b in 0..k {
            idx = (idx << 1) | usize::from(bits[s * k + b] & 1);
        }
        let (x_re, x_im) = points[idx];
        let (n_re, n_im) = complex_normal(seed, offset + s as u64);
        let y = (
            x_re + f64::from(sigma * n_re),
            x_im + f64::from(sigma * n_im),
        );
        demap_symbol(y, no_clamped, points, method, &mut llr[s * k..][..k]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qpsk() -> [(f64, f64); 4] {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        [(s, s), (s, -s), (-s, s), (-s, -s)]
    }

    #[test]
    fn high_snr_recovers_every_bit() {
        let bits = [0u8, 1, 1, 0, 1, 1, 0, 0];
        let mut llr = vec![0.0; 8];
        map_awgn_demap(&bits, &qpsk(), 2, 1e-3, 123, 0, Method::App, &mut llr);
        let decided: Vec<u8> = llr.iter().map(|&l| u8::from(l >= 0.0)).collect();
        assert_eq!(decided, bits);
    }

    #[test]
    fn offset_shifts_the_noise_stream() {
        let bits = [0u8; 8];
        let (mut a, mut b) = (vec![0.0; 8], vec![0.0; 4]);
        map_awgn_demap(&bits, &qpsk(), 2, 0.5, 7, 0, Method::MaxLog, &mut a);
        map_awgn_demap(&bits[4..], &qpsk(), 2, 0.5, 7, 2, Method::MaxLog, &mut b);
        assert_eq!(&a[4..], &b[..]);
    }
}

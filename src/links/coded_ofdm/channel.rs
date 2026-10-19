//! Fused QAM mapper + per-symbol fading `h` + Philox AWGN + coherent demapper:
//! the reference version.
//!
//! For each data symbol `s` with channel gain `h[s] = (h_re, h_im)`:
//! 1. Reads `K` coded bits (MSB first) to pick constellation point `x = points[idx]`;
//! 2. Draws `n ~ CN(0, 1)` from `philox::complex_normal(seed, offset + s)` and
//!    forms `y = h[s] * x + sqrt(no) * n`;
//! 3. Demaps `y` against the faded points `h[s] * p` with variance `no` (exact
//!    APP or max-log, matching `src/phy/mapping/demap.rs`). This is identical
//!    to `y / h[s]` with effective noise `no / |h[s]|^2`, without dividing by
//!    `|h[s]|^2` so deep fades stay numerically stable.

use crate::philox::complex_normal;
use crate::phy::mapping::{Method, demap_symbol};

/// Maps `bits` (`[num_symbols * k]`, 0 or 1), multiplies by `h` (`[num_symbols]`
/// complex pairs), adds Philox AWGN of variance `no`, and demaps into `llr`.
#[allow(clippy::too_many_arguments)]
pub fn map_fading_awgn_demap(
    bits: &[u8],
    points: &[(f64, f64)],
    h: &[(f64, f64)],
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
    assert_eq!(h.len(), num_symbols);
    let sigma = (no.max(0.0) as f32).sqrt();
    let no_clamped = no.max(1e-7);
    let mut faded = points.to_vec();

    for (s, &(h_re, h_im)) in h.iter().enumerate() {
        let mut idx = 0usize;
        for b in 0..k {
            idx = (idx << 1) | usize::from(bits[s * k + b] & 1);
        }
        for (q, &(p_re, p_im)) in faded.iter_mut().zip(points) {
            *q = (h_re * p_re - h_im * p_im, h_re * p_im + h_im * p_re);
        }
        let (hx_re, hx_im) = faded[idx];
        let (n_re, n_im) = complex_normal(seed, offset + s as u64);
        let y = (
            hx_re + f64::from(sigma * n_re),
            hx_im + f64::from(sigma * n_im),
        );
        demap_symbol(y, no_clamped, &faded, method, &mut llr[s * k..][..k]);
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
    fn high_snr_recovers_every_bit_under_arbitrary_phase_and_gain() {
        let bits = [0u8, 1, 1, 0, 1, 1, 0, 0];
        let h = [(0.5, -0.8), (-1.2, 0.3), (0.2, 0.9), (-0.7, -0.7)];
        let mut llr = vec![0.0; 8];
        map_fading_awgn_demap(&bits, &qpsk(), &h, 2, 1e-4, 7, 0, Method::App, &mut llr);
        let decided: Vec<u8> = llr.iter().map(|&l| u8::from(l >= 0.0)).collect();
        assert_eq!(decided, bits);
    }

    #[test]
    fn zero_channel_gives_zero_llr() {
        let bits = [1u8, 0, 0, 1];
        let h = [(0.0, 0.0), (0.0, 0.0)];
        let mut llr = vec![1.0; 4];
        map_fading_awgn_demap(&bits, &qpsk(), &h, 2, 0.5, 11, 0, Method::App, &mut llr);
        assert!(llr.iter().all(|&v| v.abs() < 1e-12));
    }
}

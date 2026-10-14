//! Fused QAM mapper + Philox channel + demapper: the reference version.
//!
//! For each symbol `s`, with `(n, h) = philox::complex_normal_pair(seed, offset + s)`:
//! 1. Reads `K` coded bits (MSB first) to pick constellation point `x = points[idx]`;
//! 2. Forms `y = x + sqrt(no) n` (AWGN) or `y = h x + sqrt(no) n` (Rayleigh: an
//!    i.i.d. `CN(0, 1)` gain per symbol, i.e. fast fading);
//! 3. Computes the `K` bit logits `ln(Pr(b=1|y) / Pr(b=0|y))` with either exact
//!    APP or max-log demapping (matching `src/phy/mapping/demap.rs`), the
//!    receiver knowing `h`.
//!
//! Over Rayleigh, demapping `y` against the faded points `h p` with `no` is the
//! same as Sionna's usual chain of equalising (`y / h`, noise `no / |h|^2`) and
//! demapping, but needs no division, so stays accurate in deep fades.

use crate::philox::complex_normal_pair;
use crate::phy::mapping::{Method, demap_symbol};

/// What the symbols pass through between the mapper and the demapper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    Awgn,
    Rayleigh,
}

/// Maps `bits` (`[num_symbols * k]`, 0 or 1), passes them through `channel`
/// with complex AWGN of variance `no`, keyed by `(seed, offset)`, and demaps
/// into `llr` (`[num_symbols * k]`).
#[allow(clippy::too_many_arguments)]
pub fn map_channel_demap(
    bits: &[u8],
    points: &[(f64, f64)],
    k: usize,
    no: f64,
    seed: u64,
    offset: u64,
    method: Method,
    channel: Channel,
    llr: &mut [f64],
) {
    assert!(k >= 1 && points.len() == (1 << k));
    assert!(bits.len().is_multiple_of(k) && llr.len() == bits.len());
    let num_symbols = bits.len() / k;
    let sigma = (no.max(0.0) as f32).sqrt();
    let no_clamped = no.max(1e-7);
    let mut faded = points.to_vec(); // h p, the points the receiver sees

    for s in 0..num_symbols {
        let mut idx = 0usize;
        for b in 0..k {
            idx = (idx << 1) | usize::from(bits[s * k + b] & 1);
        }
        let [(n_re, n_im), (h_re, h_im)] = complex_normal_pair(seed, offset + s as u64);
        let h = match channel {
            Channel::Awgn => (1.0, 0.0),
            Channel::Rayleigh => (f64::from(h_re), f64::from(h_im)),
        };
        for (q, &(p_re, p_im)) in faded.iter_mut().zip(points) {
            *q = (h.0 * p_re - h.1 * p_im, h.0 * p_im + h.1 * p_re);
        }
        let (hx_re, hx_im) = faded[idx];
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
    use crate::philox::complex_normal;

    fn qpsk() -> [(f64, f64); 4] {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        [(s, s), (s, -s), (-s, s), (-s, -s)]
    }

    #[test]
    fn high_snr_recovers_every_bit() {
        let bits = [0u8, 1, 1, 0, 1, 1, 0, 0];
        for channel in [Channel::Awgn, Channel::Rayleigh] {
            let mut llr = vec![0.0; 8];
            map_channel_demap(
                &bits,
                &qpsk(),
                2,
                1e-6,
                123,
                0,
                Method::App,
                channel,
                &mut llr,
            );
            let decided: Vec<u8> = llr.iter().map(|&l| u8::from(l >= 0.0)).collect();
            assert_eq!(decided, bits, "{channel:?}");
        }
    }

    #[test]
    fn offset_shifts_the_random_stream() {
        let bits = [0u8; 8];
        for channel in [Channel::Awgn, Channel::Rayleigh] {
            let (mut a, mut b) = (vec![0.0; 8], vec![0.0; 4]);
            map_channel_demap(
                &bits,
                &qpsk(),
                2,
                0.5,
                7,
                0,
                Method::MaxLog,
                channel,
                &mut a,
            );
            map_channel_demap(
                &bits[4..],
                &qpsk(),
                2,
                0.5,
                7,
                2,
                Method::MaxLog,
                channel,
                &mut b,
            );
            assert_eq!(&a[4..], &b[..]);
        }
    }

    #[test]
    fn rayleigh_equals_equalising_then_demapping() {
        // Sionna's chain: x_hat = y / h, no_eff = no / |h|^2, demap x_hat.
        let (bits, no, seed) = ([1u8, 0, 0, 1, 1, 1], 0.3, 11);
        let mut llr = vec![0.0; 6];
        map_channel_demap(
            &bits,
            &qpsk(),
            2,
            no,
            seed,
            5,
            Method::App,
            Channel::Rayleigh,
            &mut llr,
        );
        for s in 0..3 {
            let [(n_re, n_im), (h_re, h_im)] = complex_normal_pair(seed, 5 + s as u64);
            let (h_re, h_im) = (f64::from(h_re), f64::from(h_im));
            let sigma = (no as f32).sqrt(); // as the reference: sigma n in f32
            let x = qpsk()[usize::from(bits[2 * s] * 2 + bits[2 * s + 1])];
            let y_re = h_re * x.0 - h_im * x.1 + f64::from(sigma * n_re);
            let y_im = h_re * x.1 + h_im * x.0 + f64::from(sigma * n_im);
            let g = h_re * h_re + h_im * h_im;
            let x_hat = (
                (y_re * h_re + y_im * h_im) / g,
                (y_im * h_re - y_re * h_im) / g,
            );
            let mut expected = [0.0; 2];
            demap_symbol(x_hat, no / g, &qpsk(), Method::App, &mut expected);
            for b in 0..2 {
                assert!((llr[2 * s + b] - expected[b]).abs() < 1e-9 * (1.0 + expected[b].abs()));
            }
        }
    }

    #[test]
    fn awgn_noise_is_the_first_draw_of_the_pair() {
        // AWGN results are unchanged by the Rayleigh option.
        let (no, seed) = (0.2, 3);
        let mut llr = vec![0.0; 2];
        map_channel_demap(
            &[0, 0],
            &qpsk(),
            2,
            no,
            seed,
            9,
            Method::App,
            Channel::Awgn,
            &mut llr,
        );
        let (n_re, n_im) = complex_normal(seed, 9);
        let sigma = (no as f32).sqrt();
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let y = (s + f64::from(sigma * n_re), s + f64::from(sigma * n_im));
        let mut expected = [0.0; 2];
        demap_symbol(y, no, &qpsk(), Method::App, &mut expected);
        assert_eq!(llr, expected);
    }
}

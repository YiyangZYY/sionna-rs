//! Counter-based pseudorandom number generator: Philox-4x32-10.
//!
//! Follows Salmon et al., "Parallel Random Numbers: As Easy as 1, 2, 3" (SC
//! 2011). Used inside fused kernels so that CPU and GPU produce identical
//! random draws for the same `(seed, index)`, independent of batch splitting.

use std::f32::consts::TAU;

pub const M0: u32 = 0xD251_1F53;
pub const M1: u32 = 0xCD9E_8D57;
pub const W0: u32 = 0x9E37_79B9;
pub const W1: u32 = 0xBB67_AE85;

/// Ten rounds of Philox-4x32 on counter `ctr` and 64-bit `key`.
pub fn philox4x32_10(mut ctr: [u32; 4], mut key: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let p0 = u64::from(M0) * u64::from(ctr[0]);
        let p1 = u64::from(M1) * u64::from(ctr[2]);
        let (lo0, hi0) = (p0 as u32, (p0 >> 32) as u32);
        let (lo1, hi1) = (p1 as u32, (p1 >> 32) as u32);
        ctr = [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0];
        key[0] = key[0].wrapping_add(W0);
        key[1] = key[1].wrapping_add(W1);
    }
    ctr
}

/// Maps a uniform `u32` into `(0, 1)` (24-bit mantissa, never 0 or 1 so `ln`
/// stays finite, identical in `f32` on CPU and GPU).
pub fn uniform01(x: u32) -> f32 {
    ((x >> 8) as f32 + 0.5) * (1.0 / 16_777_216.0)
}

/// Box-Muller: two uniform words to one `CN(0, 1)` draw (each component has
/// variance 1/2).
fn box_muller(a: u32, b: u32) -> (f32, f32) {
    let r = (-uniform01(a).ln()).sqrt();
    let theta = TAU * uniform01(b);
    (r * theta.cos(), r * theta.sin())
}

/// Two independent standard circularly symmetric complex normal draws
/// `CN(0, 1)` from one Philox-4x32-10 call: the first from output words 0 and
/// 1, the second from words 2 and 3.
pub fn complex_normal_pair(seed: u64, index: u64) -> [(f32, f32); 2] {
    let ctr = [index as u32, (index >> 32) as u32, 0, 0];
    let key = [seed as u32, (seed >> 32) as u32];
    let out = philox4x32_10(ctr, key);
    [box_muller(out[0], out[1]), box_muller(out[2], out[3])]
}

/// One standard circularly symmetric complex normal draw `CN(0, 1)`: the first
/// of [`complex_normal_pair`].
pub fn complex_normal(seed: u64, index: u64) -> (f32, f32) {
    complex_normal_pair(seed, index)[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn philox_matches_reference_vector() {
        // Known Salmon et al. (Random123) test vector for ctr=0, key=0.
        assert_eq!(
            philox4x32_10([0, 0, 0, 0], [0, 0]),
            [0x6627_E8D5, 0xE169_C58D, 0xBC57_AC4C, 0x9B00_DBD8]
        );
    }

    #[test]
    fn complex_normal_has_zero_mean_and_unit_variance() {
        let n = 100_000usize;
        let (mut sum_re, mut sum_im, mut sum_p) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..n {
            let (re, im) = complex_normal(42, i as u64);
            sum_re += f64::from(re);
            sum_im += f64::from(im);
            sum_p += f64::from(re) * f64::from(re) + f64::from(im) * f64::from(im);
        }
        let n_f = n as f64;
        assert!((sum_re / n_f).abs() < 0.02);
        assert!((sum_im / n_f).abs() < 0.02);
        assert!((sum_p / n_f - 1.0).abs() < 0.02);
    }

    #[test]
    fn the_two_draws_of_a_pair_are_uncorrelated_cn01() {
        let n = 100_000usize;
        let (mut power, mut cross, mut square) = (0.0f64, (0.0f64, 0.0f64), (0.0f64, 0.0f64));
        for i in 0..n {
            let [(a_re, a_im), (b_re, b_im)] = complex_normal_pair(7, i as u64);
            let (a_re, a_im) = (f64::from(a_re), f64::from(a_im));
            let (b_re, b_im) = (f64::from(b_re), f64::from(b_im));
            power += b_re * b_re + b_im * b_im;
            // E[a conj(b)] = 0: independent; E[b^2] = 0: circular.
            cross.0 += a_re * b_re + a_im * b_im;
            cross.1 += a_im * b_re - a_re * b_im;
            square.0 += b_re * b_re - b_im * b_im;
            square.1 += 2.0 * b_re * b_im;
        }
        let n_f = n as f64;
        assert!((power / n_f - 1.0).abs() < 0.02);
        for v in [cross.0, cross.1, square.0, square.1] {
            assert!((v / n_f).abs() < 0.02);
        }
        assert_eq!(complex_normal_pair(7, 3)[0], complex_normal(7, 3));
    }
}

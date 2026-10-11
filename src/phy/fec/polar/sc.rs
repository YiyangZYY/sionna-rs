//! Successive-cancellation (SC) decoding of a polar code: the reference
//! version, written to be read next to the algorithm.
//!
//! Follows `PolarSCDecoder` in Sionna 2.2.1's `sionna/phy/fec/polar/decoding.py`
//! (Arikan, "Channel polarization", 2009), including where it clips.
//!
//! A polar code of length n is a binary tree: each node of length m combines
//! two children of length m/2, and the leaves are the bits u. The decoder walks
//! it depth first. A node receives m LLRs `a` and returns m re-encoded bits
//! `beta` (its part of the codeword):
//!
//! ```text
//!     left child gets   f_i = a_i [+] a_{i + m/2}                  i < m/2
//!     right child gets  g_i = (1 - 2 beta_left_i) a_i + a_{i + m/2}
//!     beta = [beta_left XOR beta_right, beta_right]
//! ```
//!
//! and a leaf decides its bit: 0 if frozen, else 1 where its LLR is <= 0.
//!
//! Notable rules:
//! - inputs are logits ln(Pr(1) / Pr(0)), as everywhere in sionna-rs; inside,
//!   LLRs ln(Pr(0) / Pr(1)), as in the literature.
//! - `f` clips its inputs to +-llr_max (30 in Sionna); `g` does not clip.

use super::boxplus::boxplus;

/// Decodes one codeword.
///
/// - `llr_ch`: `[n]` channel logits, n a power of two;
/// - `frozen`: `[n]` whether each bit of u is frozen (to 0);
/// - `u_hat`: `[n]` the decided bits of u, 0 at the frozen positions.
pub fn decode(llr_ch: &[f64], frozen: &[bool], llr_max: f64, u_hat: &mut [u8]) {
    let n = llr_ch.len();
    assert!(n.is_power_of_two() && frozen.len() == n && u_hat.len() == n);
    let llr: Vec<f64> = llr_ch.iter().map(|&l| -l).collect();
    // The children's LLRs, m/2 + m/4 + ... + 1 < n of them at once.
    let mut work = vec![0.0; n];
    let mut beta = vec![0; n];
    node(&llr, frozen, llr_max, &mut work, u_hat, &mut beta);
}

/// Decodes the subtree whose input LLRs are `a` (`[m]`), writing its leaves'
/// bits to `u` and its re-encoded bits to `beta` (both `[m]`).
fn node(a: &[f64], frozen: &[bool], llr_max: f64, work: &mut [f64], u: &mut [u8], beta: &mut [u8]) {
    let m = a.len();
    if m == 1 {
        let bit = u8::from(!frozen[0] && a[0] <= 0.0);
        (u[0], beta[0]) = (bit, bit);
        return;
    }
    let half = m / 2;
    let (child, rest) = work.split_at_mut(half);
    let (u_left, u_right) = u.split_at_mut(half);
    let (beta_left, beta_right) = beta.split_at_mut(half);

    for i in 0..half {
        child[i] = boxplus(a[i], a[i + half], llr_max);
    }
    node(child, &frozen[..half], llr_max, rest, u_left, beta_left);

    for i in 0..half {
        child[i] = (1.0 - 2.0 * f64::from(beta_left[i])) * a[i] + a[i + half];
    }
    node(child, &frozen[half..], llr_max, rest, u_right, beta_right);

    for i in 0..half {
        beta_left[i] ^= beta_right[i];
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// The codeword of `u`: x = u F^(kron log2 n), F = [[1, 0], [1, 1]], in
    /// place (Sionna's `PolarEncoder`).
    pub fn encode(u: &mut [u8]) {
        let mut stride = 1;
        while stride < u.len() {
            for block in u.chunks_mut(2 * stride) {
                let (left, right) = block.split_at_mut(stride);
                for (l, r) in left.iter_mut().zip(right.iter()) {
                    *l ^= r;
                }
            }
            stride *= 2;
        }
    }

    /// A (16, 8) code: the eight least reliable positions are frozen.
    pub fn frozen16() -> Vec<bool> {
        let frozen_pos = [0, 1, 2, 4, 8, 3, 5, 6];
        (0..16).map(|i| frozen_pos.contains(&i)).collect()
    }

    /// The channel logits of `u`'s codeword, `amp` sure of every bit.
    pub fn logits(u: &[u8], amp: f64) -> Vec<f64> {
        let mut x = u.to_vec();
        encode(&mut x);
        x.iter().map(|&b| if b == 1 { amp } else { -amp }).collect()
    }

    pub fn info_bits(frozen: &[bool], seed: u32) -> Vec<u8> {
        let mut state = seed;
        frozen
            .iter()
            .map(|&f| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
                u8::from(!f && (state >> 16) & 1 == 1)
            })
            .collect()
    }

    #[test]
    fn decodes_a_clean_codeword() {
        let frozen = frozen16();
        for seed in 0..8 {
            let u = info_bits(&frozen, seed);
            let mut u_hat = vec![9; 16];
            decode(&logits(&u, 4.0), &frozen, 30.0, &mut u_hat);
            assert_eq!(u_hat, u);
        }
    }

    #[test]
    fn corrects_a_weak_wrong_bit() {
        let frozen = frozen16();
        let u = info_bits(&frozen, 3);
        let mut llr = logits(&u, 4.0);
        llr[5] *= -0.5; // wrong, but unsure
        let mut u_hat = vec![0; 16];
        decode(&llr, &frozen, 30.0, &mut u_hat);
        assert_eq!(u_hat, u);
    }

    #[test]
    fn encode_is_its_own_inverse() {
        let mut x = vec![1, 0, 1, 1, 0, 0, 1, 0];
        let original = x.clone();
        encode(&mut x);
        assert_ne!(x, original);
        encode(&mut x);
        assert_eq!(x, original);
    }
}

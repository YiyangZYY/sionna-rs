//! Belief-propagation (BP) decoding of a polar code: the reference version,
//! written to be read next to the algorithm.
//!
//! Follows `PolarBPDecoder` in Sionna 2.2.1's `sionna/phy/fec/polar/decoding.py`
//! (Arikan, "A performance comparison of polar codes and Reed-Muller codes",
//! 2008), including where it clips.
//!
//! The encoder's factor graph has log2(n) stages of n/2 butterflies. Stage s
//! joins positions i1 and i2 = i1 + 2^s. Two kinds of messages run along it:
//! right ones `r`, from u towards the codeword (the frozen bits start them at
//! +llr_max, meaning surely 0), and left ones `l`, from the channel towards u.
//! Each butterfly computes
//!
//! ```text
//!     r1' = r1 [+] (l2 + r2)        l1' = l1 [+] (l2 + r2)
//!     r2' = (r1 [+] l1) + r2        l2' = (r1 [+] l1) + l2
//! ```
//!
//! An iteration sweeps the right messages from u to the channel, using the left
//! messages of the iteration before (zero in the first), then the left messages
//! from the channel back to u. The decision on u is its last left message.
//!
//! Notable rules:
//! - inputs and outputs are logits ln(Pr(1) / Pr(0)), as everywhere in
//!   sionna-rs; the messages are LLRs ln(Pr(0) / Pr(1)), as in the literature.
//! - boxplus clips its inputs to +-llr_max (19.3 in Sionna); the sums do not.

use super::boxplus::boxplus;

/// Decodes one codeword.
///
/// - `llr_ch`: `[n]` channel logits, n a power of two of at least 2;
/// - `frozen`: `[n]` whether each bit of u is frozen (to 0);
/// - `u_llr`: `[n]` the logits of every bit of u.
pub fn decode(llr_ch: &[f64], frozen: &[bool], num_iter: usize, llr_max: f64, u_llr: &mut [f64]) {
    let n = llr_ch.len();
    assert!(n.is_power_of_two() && n >= 2 && frozen.len() == n && u_llr.len() == n);
    let num_stages = n.trailing_zeros() as usize;

    // r[s] enters stage s from the left, l[s] leaves it to the left; l[num_stages]
    // is the channel. r[num_stages] would never be read, so it is not kept.
    let mut r = vec![vec![0.0; n]; num_stages];
    let mut l = vec![vec![0.0; n]; num_stages + 1];
    for (r0, &f) in r[0].iter_mut().zip(frozen) {
        *r0 = if f { llr_max } else { 0.0 };
    }
    for (lc, &x) in l[num_stages].iter_mut().zip(llr_ch) {
        *lc = -x;
    }

    for _ in 0..num_iter {
        // Right messages, from u to the channel.
        for s in 0..num_stages - 1 {
            let (r_in, r_out) = r.split_at_mut(s + 1);
            for (i1, i2) in butterflies(n, s) {
                let (r1, r2, l1, l2) = (r_in[s][i1], r_in[s][i2], l[s + 1][i1], l[s + 1][i2]);
                r_out[0][i1] = boxplus(r1, l2 + r2, llr_max);
                r_out[0][i2] = boxplus(r1, l1, llr_max) + r2;
            }
        }
        // Left messages, from the channel to u.
        for s in (0..num_stages).rev() {
            let (l_out, l_in) = l.split_at_mut(s + 1);
            for (i1, i2) in butterflies(n, s) {
                let (r1, r2, l1, l2) = (r[s][i1], r[s][i2], l_in[0][i1], l_in[0][i2]);
                l_out[s][i1] = boxplus(l1, l2 + r2, llr_max);
                l_out[s][i2] = boxplus(r1, l1, llr_max) + l2;
            }
        }
    }

    for (out, &x) in u_llr.iter_mut().zip(&l[0]) {
        *out = -x;
    }
}

/// The butterflies of stage `s`: `(i1, i1 + 2^s)` for every i1 with bit s clear.
fn butterflies(n: usize, s: usize) -> impl Iterator<Item = (usize, usize)> {
    let stride = 1 << s;
    (0..n)
        .filter(move |i| i & stride == 0)
        .map(move |i| (i, i + stride))
}

#[cfg(test)]
mod tests {
    use super::super::sc::tests::{frozen16, info_bits, logits};
    use super::*;

    fn hard(u_llr: &[f64]) -> Vec<u8> {
        u_llr.iter().map(|&x| u8::from(x >= 0.0)).collect()
    }

    #[test]
    fn decodes_a_clean_codeword() {
        let frozen = frozen16();
        for seed in 0..8 {
            let u = info_bits(&frozen, seed);
            let mut u_llr = vec![0.0; 16];
            decode(&logits(&u, 4.0), &frozen, 5, 19.3, &mut u_llr);
            let info = |b: &[u8]| -> Vec<u8> {
                b.iter()
                    .zip(&frozen)
                    .filter(|p| !p.1)
                    .map(|p| *p.0)
                    .collect()
            };
            assert_eq!(info(&hard(&u_llr)), info(&u));
        }
    }

    #[test]
    fn the_butterflies_cover_every_position_once() {
        for s in 0..3 {
            let mut seen: Vec<usize> = butterflies(8, s).flat_map(|(a, b)| [a, b]).collect();
            seen.sort();
            assert_eq!(seen, (0..8).collect::<Vec<_>>());
        }
    }
}

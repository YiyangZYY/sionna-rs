//! Ordered-statistics decoding (OSD) of a binary linear code: the reference
//! version.
//!
//! Follows `OSDecoder` in Sionna 2.2.1's `sionna/phy/fec/linear/decoding.py`
//! (Fossorier and Lin, 1995), step for step as the PyTorch reference
//! (`python/sionna_rs/phy/fec/linear/decoding.py`) writes it:
//!
//! 1. sort the positions by `|llr|`, most reliable first (ties keep their
//!    order), the logits clipped to +-100;
//! 2. Gauss-Jordan eliminate G with its columns in that order, row i pivoting
//!    on its first one; the pivots are the most reliable basis (MRB), and
//!    the columns are reordered to `[pivots | the rest]`;
//! 3. re-encode the hard decisions on the MRB (order 0);
//! 4. flip every set of 1..=t information bits, by size and then in
//!    lexicographic order, keeping a candidate only if strictly closer.
//!
//! Closeness is `mean_i log(1 + exp(llr_i (1 - 2 c_i)))`. Rows are bitsets
//! of 64-bit words, so a candidate is a few XORs.

use crate::{Error, Result};

const LLR_MAX: f64 = 100.0;

/// A row of bits, `n` of them in `ceil(n / 64)` words.
type Bits = Vec<u64>;

fn get(b: &[u64], i: usize) -> bool {
    (b[i / 64] >> (i % 64)) & 1 == 1
}

fn set(b: &mut [u64], i: usize) {
    b[i / 64] |= 1 << (i % 64);
}

fn xor(a: &mut [u64], b: &[u64]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x ^= y;
    }
}

/// Decodes one word: `llr` (`[n]` logits) into the codeword `c_hat` (`[n]`)
/// of the code with generator matrix `gm` (`[k, n]`, 0 or 1).
pub fn decode(gm: &[u8], k: usize, llr: &[f64], t: usize, c_hat: &mut [u8]) -> Result<()> {
    let n = llr.len();
    assert!(gm.len() == k * n && c_hat.len() == n && k <= n);
    let words = n.div_ceil(64);
    let llr: Vec<f64> = llr.iter().map(|v| v.clamp(-LLR_MAX, LLR_MAX)).collect();

    // 1. Most reliable first.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| llr[b].abs().total_cmp(&llr[a].abs()));

    // 2. G with its columns in that order, eliminated.
    let mut rows: Vec<Bits> = (0..k)
        .map(|r| {
            let mut row = vec![0; words];
            for (j, &col) in order.iter().enumerate() {
                if gm[r * n + col] == 1 {
                    set(&mut row, j);
                }
            }
            row
        })
        .collect();
    let mut pivots = Vec::with_capacity(k);
    for i in 0..k {
        let p = (0..n)
            .find(|&j| get(&rows[i], j))
            .ok_or_else(|| Error::Invalid("the generator matrix is not of full rank".into()))?;
        pivots.push(p);
        let pivot_row = rows[i].clone();
        for (r, row) in rows.iter_mut().enumerate() {
            if r != i && get(row, p) {
                xor(row, &pivot_row);
            }
        }
    }
    let mut is_pivot = vec![false; n];
    pivots.iter().for_each(|&p| is_pivot[p] = true);
    let mrb_order: Vec<usize> = pivots
        .iter()
        .copied()
        .chain((0..n).filter(|&j| !is_pivot[j]))
        .collect();
    // Positions in the received word of the reordered columns, and the rows
    // in that column order.
    let position: Vec<usize> = mrb_order.iter().map(|&j| order[j]).collect();
    let rows: Vec<Bits> = rows
        .iter()
        .map(|row| {
            let mut out = vec![0; words];
            for (j, &col) in mrb_order.iter().enumerate() {
                if get(row, col) {
                    set(&mut out, j);
                }
            }
            out
        })
        .collect();
    let llr: Vec<f64> = position.iter().map(|&i| llr[i]).collect();

    // The penalty of each bit as 0 and as 1.
    let pen0: Vec<f64> = llr.iter().map(|&l| l.exp().ln_1p()).collect();
    let pen1: Vec<f64> = llr.iter().map(|&l| (-l).exp().ln_1p()).collect();
    let distance = |c: &[u64]| -> f64 {
        (0..n)
            .map(|i| if get(c, i) { pen1[i] } else { pen0[i] })
            .sum::<f64>()
            / n as f64
    };

    // 3. Order 0.
    let mut c0 = vec![0; words];
    for (i, row) in rows.iter().enumerate() {
        if llr[i] > 0.0 {
            xor(&mut c0, row);
        }
    }
    let (mut best, mut d_best) = (c0.clone(), distance(&c0));

    // 4. Every pattern of 1..=t flips, in itertools.combinations order.
    let mut cand = vec![0; words];
    for size in 1..=t.min(k) {
        let mut idx: Vec<usize> = (0..size).collect();
        loop {
            cand.copy_from_slice(&c0);
            for &i in &idx {
                xor(&mut cand, &rows[i]);
            }
            let d = distance(&cand);
            if d < d_best {
                (d_best, best) = (d, cand.clone());
            }
            // The next combination: bump the last index that can move.
            let Some(m) = (0..size).rev().find(|&m| idx[m] < k - size + m) else {
                break;
            };
            idx[m] += 1;
            for j in m + 1..size {
                idx[j] = idx[j - 1] + 1;
            }
        }
    }

    for (j, &i) in position.iter().enumerate() {
        c_hat[i] = u8::from(get(&best, j));
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// G of the (7, 4) Hamming code, systematic.
    pub const HAMMING: [u8; 28] = [
        1, 0, 0, 0, 1, 1, 0, //
        0, 1, 0, 0, 0, 1, 1, //
        0, 0, 1, 0, 1, 1, 1, //
        0, 0, 0, 1, 1, 0, 1, //
    ];

    pub fn encode(u: &[u8]) -> Vec<u8> {
        (0..7)
            .map(|j| {
                (0..4)
                    .map(|i| u[i] & HAMMING[i * 7 + j])
                    .fold(0, |a, b| a ^ b)
            })
            .collect()
    }

    fn logits(c: &[u8], amp: f64) -> Vec<f64> {
        c.iter().map(|&b| if b == 1 { amp } else { -amp }).collect()
    }

    #[test]
    fn order_zero_returns_a_clean_codeword() {
        for m in 0..16u8 {
            let u: Vec<u8> = (0..4).map(|i| (m >> i) & 1).collect();
            let c = encode(&u);
            let mut c_hat = vec![9; 7];
            decode(&HAMMING, 4, &logits(&c, 3.0), 0, &mut c_hat).unwrap();
            assert_eq!(c_hat, c);
        }
    }

    #[test]
    fn full_order_is_maximum_likelihood() {
        // With t = k every codeword is a candidate: OSD is ML decoding.
        let llr = [0.3, -1.2, 0.8, -0.1, 0.5, -0.7, 0.2];
        let penalty = |c: &[u8]| -> f64 {
            llr.iter()
                .zip(c)
                .map(|(&l, &b)| (l * (1.0 - 2.0 * f64::from(b))).exp().ln_1p())
                .sum()
        };
        let ml = (0..16u8)
            .map(|m| encode(&(0..4).map(|i| (m >> i) & 1).collect::<Vec<_>>()))
            .min_by(|a, b| penalty(a).total_cmp(&penalty(b)))
            .unwrap();
        let mut c_hat = vec![0; 7];
        decode(&HAMMING, 4, &llr, 4, &mut c_hat).unwrap();
        assert_eq!(c_hat, ml);
    }

    #[test]
    fn a_rank_deficient_matrix_is_refused() {
        let mut gm = HAMMING;
        gm[21..].copy_from_slice(&HAMMING[..7]); // row 3 = row 0
        assert!(decode(&gm, 4, &[1.0; 7], 1, &mut [0; 7]).is_err());
    }
}

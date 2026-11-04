//! Viterbi decoding of a convolutional code: the reference version.
//!
//! Follows `ViterbiDecoder` in Sionna 2.2.1's `sionna/phy/fec/conv/decoding.py`
//! (Viterbi, 1967). Each step adds a branch metric to the metric of the state
//! a transition leaves, keeps the smaller of the two arriving at each state,
//! and remembers which; the path is then traced back from the zero state
//! (terminated code) or the best one.
//!
//! The branch metric of an output symbol is, over its bits b_j,
//! - soft (logits y_j): `sum_j (1 - 2 b_j) y_j`, small where the logits agree;
//! - hard (bits y_j): `sum_j |(y_j mod 2) - b_j|`, the Hamming distance.
//!
//! Ties go to the first arrival, and the end state to the first best, as
//! PyTorch's `min` and `argmin` pick them.

use super::trellis::Trellis;

/// The metric every state but the zero state starts with.
const UNREACHED: f64 = 1048576.0; // 2^20, as in Sionna

/// Decodes one codeword `y` (`[num_syms conv_n]`) into the inputs of its
/// most likely path, `u_hat` (`[num_syms]`, termination included).
pub fn decode(tr: &Trellis, y: &[f64], hard: bool, terminate: bool, u_hat: &mut [u8]) {
    let (ns, conv_n) = (tr.ns, tr.conv_n);
    let num_syms = u_hat.len();
    assert_eq!(y.len(), num_syms * conv_n);

    let mut metric = vec![UNREACHED; ns];
    metric[0] = 0.0;
    let mut next = vec![0.0; ns];
    let mut bm = vec![0.0; 1 << conv_n];
    let mut survivor = vec![0u8; num_syms * ns]; // which arrival won, per step and state
    for (t, y_t) in y.chunks(conv_n).enumerate() {
        for (sym, m) in bm.iter_mut().enumerate() {
            *m = (0..conv_n)
                .map(|j| {
                    let b = f64::from(tr.bit(sym, j));
                    if hard {
                        (y_t[j].rem_euclid(2.0) - b).abs()
                    } else {
                        (1.0 - 2.0 * b) * y_t[j]
                    }
                })
                .sum();
        }
        for s in 0..ns {
            let [c0, c1] = [0, 1].map(|i| {
                let from = tr.from_nodes[s][i];
                metric[from] + bm[tr.op_by_fromnode[from][tr.ip_by_tonode[s][i]]]
            });
            let best = usize::from(c1 < c0);
            survivor[t * ns + s] = best as u8;
            next[s] = if best == 1 { c1 } else { c0 };
        }
        std::mem::swap(&mut metric, &mut next);
    }

    let mut state = if terminate {
        0
    } else {
        (0..ns).fold(0, |best, s| if metric[s] < metric[best] { s } else { best })
    };
    for t in (0..num_syms).rev() {
        let i = usize::from(survivor[t * ns + state]);
        u_hat[t] = tr.ip_by_tonode[state][i] as u8;
        state = tr.from_nodes[state][i];
    }
}

#[cfg(test)]
mod tests {
    use super::super::trellis::{encode, tests::*};
    use super::*;

    fn logits(cw: &[u8], amp: f64) -> Vec<f64> {
        cw.iter()
            .map(|&b| if b == 1 { amp } else { -amp })
            .collect()
    }

    #[test]
    fn decodes_clean_codewords() {
        for (gen_poly, rsc, num_term) in [
            (vec!["101", "111"], false, 0),
            (vec!["1011", "1101", "1111"], false, 3),
            (vec!["1011", "1101"], true, 3),
        ] {
            let tr = trellis(&gen_poly, rsc);
            let u = bits(30, 5);
            let mut cw = vec![0; (30 + num_term) * tr.conv_n];
            encode(&tr, &u, num_term, &mut cw);
            for hard in [false, true] {
                let y: Vec<f64> = if hard {
                    cw.iter().map(|&b| f64::from(b)).collect()
                } else {
                    logits(&cw, 3.0)
                };
                let mut u_hat = vec![9; 30 + num_term];
                decode(&tr, &y, hard, num_term > 0, &mut u_hat);
                assert_eq!(u_hat[..30], u[..]);
            }
        }
    }

    #[test]
    fn corrects_a_flipped_bit() {
        let tr = trellis(&["101", "111"], false);
        let u = bits(24, 2);
        let mut cw = vec![0; 48];
        encode(&tr, &u, 0, &mut cw);
        let mut y: Vec<f64> = cw.iter().map(|&b| f64::from(b)).collect();
        y[11] = 1.0 - y[11];
        let mut u_hat = vec![0; 24];
        decode(&tr, &y, true, false, &mut u_hat);
        assert_eq!(u_hat, u);
    }
}

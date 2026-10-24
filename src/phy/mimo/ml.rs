//! Maximum-likelihood (ML) MIMO detector — readable CPU reference.
//!
//! Follows `MaximumLikelihoodDetector` in Sionna 2.2.1's `sionna/phy/mimo/detection.py`.
//! Iterates over all `P^S` candidate symbol vectors in O(1) memory per batch item,
//! computing `exponents = -||y - H x||^2 + sum_j prior[j, idx_j]` and reducing
//! per `(stream, point)` with either `max` (`maxlog`) or `logsumexp` (`app`).

use crate::Real;
use rayon::prelude::*;

#[inline]
fn lse_add(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    if a > b {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

/// Computes per-stream symbol logits `[batch, s, p]` from whitened
/// `y` (`[batch, m, 2]`), `h` (`[batch, m, s, 2]`), `points` (`[p, 2]`),
/// and optional `prior` (`[batch, s, p]`).
#[allow(clippy::too_many_arguments)]
pub fn ml_logits<T: Real>(
    out_logits: &mut [T],
    y: &[T],
    h: &[T],
    points: &[T],
    prior: Option<&[T]>,
    batch: usize,
    m: usize,
    s: usize,
    p: usize,
    maxlog: bool,
) {
    let pts: Vec<(f64, f64)> = (0..p)
        .map(|i| (points[2 * i].to_f64(), points[2 * i + 1].to_f64()))
        .collect();
    let y_stride = 2 * m;
    let h_stride = 2 * m * s;
    let sp = s * p;

    out_logits
        .par_chunks_mut(sp)
        .enumerate()
        .for_each(|(b, out_b)| {
            if b >= batch {
                return;
            }
            let yb = &y[b * y_stride..(b + 1) * y_stride];
            let hb = &h[b * h_stride..(b + 1) * h_stride];
            let pb = prior.map(|pr| &pr[b * sp..(b + 1) * sp]);

            let mut acc = vec![f64::NEG_INFINITY; sp];
            let mut idx = vec![0usize; s];

            loop {
                // Compute -||y - H x||^2
                let mut dist_sq = 0.0f64;
                for row in 0..m {
                    let mut sum_re = 0.0f64;
                    let mut sum_im = 0.0f64;
                    let row_off = 2 * row * s;
                    for col in 0..s {
                        let h_re = hb[row_off + 2 * col].to_f64();
                        let h_im = hb[row_off + 2 * col + 1].to_f64();
                        let (x_re, x_im) = pts[idx[col]];
                        sum_re += h_re * x_re - h_im * x_im;
                        sum_im += h_re * x_im + h_im * x_re;
                    }
                    let d_re = yb[2 * row].to_f64() - sum_re;
                    let d_im = yb[2 * row + 1].to_f64() - sum_im;
                    dist_sq += d_re * d_re + d_im * d_im;
                }
                let mut exp_val = -dist_sq;
                if let Some(pr) = pb {
                    for col in 0..s {
                        exp_val += pr[col * p + idx[col]].to_f64();
                    }
                }

                // Accumulate into logits[col, idx[col]]
                if maxlog {
                    for (col, &sym_i) in idx.iter().enumerate() {
                        let slot = col * p + sym_i;
                        if exp_val > acc[slot] {
                            acc[slot] = exp_val;
                        }
                    }
                } else {
                    for (col, &sym_i) in idx.iter().enumerate() {
                        let slot = col * p + sym_i;
                        acc[slot] = lse_add(acc[slot], exp_val);
                    }
                }

                // Increment odometer (LSB at s - 1)
                let mut carry = true;
                for col in (0..s).rev() {
                    idx[col] += 1;
                    if idx[col] < p {
                        carry = false;
                        break;
                    }
                    idx[col] = 0;
                }
                if carry {
                    break;
                }
            }

            for i in 0..sp {
                out_b[i] = T::from_f64(acc[i]);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::philox::complex_normal;

    const QPSK: [f64; 8] = [1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0];

    fn randn(seed: u64, n: usize) -> Vec<f64> {
        (0..n as u64)
            .flat_map(|i| {
                let (re, im) = complex_normal(seed, i);
                [f64::from(re), f64::from(im)]
            })
            .collect()
    }

    /// `y = H x` for complex `h [m, s]` and the QPSK points `idx [s]`.
    fn noiseless(h: &[f64], idx: &[usize], m: usize, s: usize) -> Vec<f64> {
        let mut y = vec![0.0; 2 * m];
        for row in 0..m {
            for col in 0..s {
                let (hr, hi) = (h[2 * (row * s + col)], h[2 * (row * s + col) + 1]);
                let (xr, xi) = (QPSK[2 * idx[col]], QPSK[2 * idx[col] + 1]);
                y[2 * row] += hr * xr - hi * xi;
                y[2 * row + 1] += hr * xi + hi * xr;
            }
        }
        y
    }

    #[test]
    fn one_stream_logits_are_minus_the_distance_to_each_point() {
        let (batch, m, p) = (3, 2, 4);
        let (y, h) = (randn(1, batch * m), randn(2, batch * m));
        for maxlog in [true, false] {
            let mut out = vec![0.0; batch * p];
            ml_logits(&mut out, &y, &h, &QPSK, None, batch, m, 1, p, maxlog);
            for b in 0..batch {
                for i in 0..p {
                    let mut d = 0.0;
                    for row in 0..m {
                        let k = 2 * (b * m + row);
                        let (hr, hi) = (h[k], h[k + 1]);
                        let (xr, xi) = (QPSK[2 * i], QPSK[2 * i + 1]);
                        d += (y[k] - (hr * xr - hi * xi)).powi(2)
                            + (y[k + 1] - (hr * xi + hi * xr)).powi(2);
                    }
                    assert!((out[b * p + i] + d).abs() < 1e-12, "b={b} i={i}");
                }
            }
        }
    }

    #[test]
    fn noiseless_2x2_puts_the_maximum_on_the_sent_points() {
        let (m, s, p) = (2, 2, 4);
        let h = randn(3, m * s);
        for sent in [[0, 3], [2, 1], [1, 1]] {
            let y = noiseless(&h, &sent, m, s);
            let (mut maxlog, mut app) = (vec![0.0; s * p], vec![0.0; s * p]);
            ml_logits(&mut maxlog, &y, &h, &QPSK, None, 1, m, s, p, true);
            ml_logits(&mut app, &y, &h, &QPSK, None, 1, m, s, p, false);
            for st in 0..s {
                for i in 0..p {
                    let v = maxlog[st * p + i];
                    if i == sent[st] {
                        assert_eq!(v, 0.0);
                    } else {
                        assert!(v < 0.0);
                    }
                    // log-sum-exp is never below the max of its terms.
                    assert!(app[st * p + i] >= v - 1e-12);
                }
            }
        }
    }

    #[test]
    fn a_prior_adds_to_the_logits() {
        let (m, p) = (2, 4);
        let (y, h) = (randn(4, m), randn(5, m));
        let prior = [0.5, -1.0, 2.0, 0.0];
        let (mut plain, mut with) = (vec![0.0; p], vec![0.0; p]);
        ml_logits(&mut plain, &y, &h, &QPSK, None, 1, m, 1, p, true);
        ml_logits(&mut with, &y, &h, &QPSK, Some(&prior), 1, m, 1, p, true);
        for i in 0..p {
            assert!((with[i] - plain[i] - prior[i]).abs() < 1e-12);
        }
    }
}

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

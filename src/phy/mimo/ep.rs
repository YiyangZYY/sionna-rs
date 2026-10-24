//! Expectation Propagation (EP) MIMO detector — readable CPU reference.
//!
//! Follows `EPDetector` in Sionna 2.2.1's `sionna/phy/mimo/detection.py`.
//! Runs all `num_iter` iterations in `f64` per batch item, using Cholesky
//! factorisation of the symmetric positive definite matrix
//! `A = H^T H + 0.5 * diag(lam)` to compute `mu = A^{-1} (H^T y + 0.5 * gam)`
//! and `sigma = 0.5 * diag(A^{-1})`.

use crate::Real;
use rayon::prelude::*;

/// In-place lower Cholesky `A = L L^T` for an `n x n` SPD matrix stored row-major.
#[inline]
pub(crate) fn cholesky_lower(a: &mut [f64], n: usize) {
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                a[i * n + j] = sum.max(1e-30).sqrt();
            } else {
                a[i * n + j] = sum / a[j * n + j];
            }
        }
        for j in (i + 1)..n {
            a[i * n + j] = 0.0;
        }
    }
}

/// Solves `L L^T x = b` given lower-triangular `L`.
#[inline]
pub(crate) fn cholesky_solve(l: &[f64], b: &[f64], x: &mut [f64], n: usize) {
    // Forward substitution: L z = b
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    // Backward substitution: L^T x = z
    for i in (0..n).rev() {
        let mut sum = x[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
}

/// Computes `L^{-1}` (lower triangular) from lower triangular `L`.
#[inline]
pub(crate) fn invert_lower(l: &[f64], l_inv: &mut [f64], n: usize) {
    l_inv.fill(0.0);
    for j in 0..n {
        l_inv[j * n + j] = 1.0 / l[j * n + j];
        for i in (j + 1)..n {
            let mut sum = 0.0;
            for k in j..i {
                sum -= l[i * n + k] * l_inv[k * n + j];
            }
            l_inv[i * n + j] = sum / l[i * n + i];
        }
    }
}

/// Runs `num_iter` EP iterations on `[batch, n, n]` `h_t_h` and `[batch, n]` `h_t_y`,
/// writing final PAM symbol logits `[batch, n, p]` to `out_logits`.
#[allow(clippy::too_many_arguments)]
pub fn ep_loop<T: Real>(
    out_logits: &mut [T],
    h_t_h: &[T],
    h_t_y: &[T],
    points: &[T],
    batch: usize,
    n: usize,
    p: usize,
    num_iter: usize,
    beta: f64,
    es: f64,
    prec: f64,
) {
    let pts: Vec<f64> = (0..p).map(|i| points[i].to_f64()).collect();
    let nn = n * n;
    let np = n * p;
    let no = 0.5f64;

    out_logits
        .par_chunks_mut(np)
        .enumerate()
        .for_each(|(b, out_b)| {
            if b >= batch {
                return;
            }
            let hth_b = &h_t_h[b * nn..(b + 1) * nn];
            let hty_b = &h_t_y[b * n..(b + 1) * n];

            let mut lam = vec![1.0 / es; n];
            let mut gam = vec![0.0f64; n];
            let mut a = vec![0.0f64; nn];
            let mut l_inv = vec![0.0f64; nn];
            let mut rhs = vec![0.0f64; n];
            let mut mu = vec![0.0f64; n];
            let mut sigma = vec![0.0f64; n];
            let mut logits = vec![0.0f64; np];

            for _ in 0..num_iter {
                // Build A = H^T H + 0.5 * diag(lam) and rhs = H^T y + 0.5 * gam
                for i in 0..n {
                    for j in 0..n {
                        a[i * n + j] = hth_b[i * n + j].to_f64();
                    }
                    a[i * n + i] += no * lam[i];
                    rhs[i] = hty_b[i].to_f64() + no * gam[i];
                }

                cholesky_lower(&mut a, n);
                cholesky_solve(&a, &rhs, &mut mu, n);
                invert_lower(&a, &mut l_inv, n);

                // sigma_i = 0.5 * (A^{-1})_{i,i} = 0.5 * sum_{j >= i} (L^{-1})_{j,i}^2
                for i in 0..n {
                    let mut diag_val = 0.0f64;
                    for j in i..n {
                        let v = l_inv[j * n + i];
                        diag_val += v * v;
                    }
                    sigma[i] = no * diag_val;
                }

                // Cavity (v_obs, x_obs), PAM moment matching, damped (lam, gam) update
                for i in 0..n {
                    let inv_sig = 1.0 / sigma[i];
                    let v_obs = (1.0 / (inv_sig - lam[i])).max(prec);
                    let x_obs = v_obs * (mu[i] * inv_sig - gam[i]);

                    let inv_2v = -0.5 / v_obs;
                    let mut max_l = f64::NEG_INFINITY;
                    for m in 0..p {
                        let d = x_obs - pts[m];
                        let lg = d * d * inv_2v;
                        logits[i * p + m] = lg;
                        if lg > max_l {
                            max_l = lg;
                        }
                    }

                    let mut sum_w = 0.0f64;
                    let mut mean = 0.0f64;
                    for m in 0..p {
                        let w = (logits[i * p + m] - max_l).exp();
                        sum_w += w;
                        mean += w * pts[m];
                    }
                    mean /= sum_w;

                    let mut var = 0.0f64;
                    for m in 0..p {
                        let w = (logits[i * p + m] - max_l).exp() / sum_w;
                        let d = pts[m] - mean;
                        var += w * d * d;
                    }
                    var = var.max(prec);

                    let lam_prop = 1.0 / var - 1.0 / v_obs;
                    let gam_prop = mean / var - x_obs / v_obs;
                    if lam_prop >= 0.0 {
                        lam[i] = (1.0 - beta) * lam_prop + beta * lam[i];
                        gam[i] = (1.0 - beta) * gam_prop + beta * gam[i];
                    }
                }
            }

            for i in 0..np {
                out_b[i] = T::from_f64(logits[i]);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::philox::complex_normal;

    /// A random real `[rows, cols]` matrix, scaled by `scale`.
    fn randn(seed: u64, rows: usize, cols: usize, scale: f64) -> Vec<f64> {
        (0..(rows * cols) as u64)
            .map(|i| f64::from(complex_normal(seed, i).0) * scale)
            .collect()
    }

    fn gram(h: &[f64], m: usize, n: usize) -> Vec<f64> {
        let mut g = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                g[i * n + j] = (0..m).map(|k| h[k * n + i] * h[k * n + j]).sum();
            }
        }
        g
    }

    #[test]
    fn cholesky_helpers_factor_solve_and_invert() {
        let n = 5;
        let mut a = gram(&randn(1, n, n, 1.0), n, n);
        for i in 0..n {
            a[i * n + i] += 1.0;
        }
        let mut l = a.clone();
        cholesky_lower(&mut l, n);
        for i in 0..n {
            for j in 0..n {
                let llt: f64 = (0..n).map(|k| l[i * n + k] * l[j * n + k]).sum();
                assert!((llt - a[i * n + j]).abs() < 1e-12);
            }
        }
        let b = randn(2, n, 1, 1.0);
        let mut x = vec![0.0; n];
        cholesky_solve(&l, &b, &mut x, n);
        for i in 0..n {
            let ax: f64 = (0..n).map(|k| a[i * n + k] * x[k]).sum();
            assert!((ax - b[i]).abs() < 1e-12);
        }
        let mut l_inv = vec![0.0; n * n];
        invert_lower(&l, &mut l_inv, n);
        for i in 0..n {
            for j in 0..n {
                let v: f64 = (0..n).map(|k| l[i * n + k] * l_inv[k * n + j]).sum();
                assert!((v - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn noiseless_high_snr_detection_recovers_the_sent_pam_symbols() {
        // Real-valued 6x4 system with 4-PAM; noise variance is 0.5, so a large H is high SNR.
        let (m, n, p) = (6, 4, 4);
        let pam = [-3.0, -1.0, 1.0, 3.0];
        let es = 5.0;
        let h = randn(3, m, n, 10.0);
        let h_t_h = gram(&h, m, n);
        let sent = [1usize, 3, 0, 2];
        let y: Vec<f64> = (0..m)
            .map(|k| (0..n).map(|j| h[k * n + j] * pam[sent[j]]).sum())
            .collect();
        let h_t_y: Vec<f64> = (0..n)
            .map(|j| (0..m).map(|k| h[k * n + j] * y[k]).sum())
            .collect();

        for num_iter in [1, 10] {
            let mut logits = vec![0.0; n * p];
            ep_loop(
                &mut logits,
                &h_t_h,
                &h_t_y,
                &pam,
                1,
                n,
                p,
                num_iter,
                0.9,
                es,
                1e-12,
            );
            assert!(logits.iter().all(|v| v.is_finite()));
            for (i, &s) in sent.iter().enumerate() {
                let row = &logits[i * p..(i + 1) * p];
                let best = (0..p).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
                assert_eq!(best, s, "stream {i} after {num_iter} iterations");
            }
        }
    }
}

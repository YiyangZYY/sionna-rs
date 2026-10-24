//! MMSE-PIC MIMO detector — readable CPU reference.
//!
//! Follows `MMSEPICDetector` in Sionna 2.2.1's `sionna/phy/mimo/detection.py`.
//! Uses the exact Woodbury + Cholesky identity for `A = G_r diag(v) + I`:
//!
//!   `M = I + S G_r S`  where `S = diag(sqrt(v))` (always SPD with eigenvalues >= 1),
//!   `A^{-1} = I - G_r S M^{-1} S`,
//!
//! which avoids pivoting and stays exact even when `v_i == 0`.

use crate::Real;
use crate::phy::mimo::ep::{cholesky_lower, invert_lower};
use rayon::prelude::*;

#[inline]
fn log_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        -(-x).exp().ln_1p()
    } else {
        x - x.exp().ln_1p()
    }
}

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

/// Runs `num_iter` MMSE-PIC self-iterations, writing extrinsic bit LLRs
/// `[batch, s, num_bits]` to `out_llr_e`.
#[allow(clippy::too_many_arguments)]
pub fn mmse_pic_loop<T: Real>(
    out_llr_e: &mut [T],
    y_mf: &[T],
    g: &[T],
    gr: &[T],
    llr_a_init: &[T],
    points: &[T],
    batch: usize,
    s: usize,
    num_bits: usize,
    num_iter: usize,
    maxlog: bool,
    epsilon: f64,
) {
    let p = 1usize << num_bits;
    let pts: Vec<(f64, f64)> = (0..p)
        .map(|i| (points[2 * i].to_f64(), points[2 * i + 1].to_f64()))
        .collect();
    let n = 2 * s;
    let nn = n * n;
    let sk = s * num_bits;
    let y_stride = 2 * s;
    let g_stride = 2 * s * s;

    out_llr_e
        .par_chunks_mut(sk)
        .enumerate()
        .for_each(|(b, out_b)| {
            if b >= batch {
                return;
            }
            let ymfb = &y_mf[b * y_stride..(b + 1) * y_stride];
            let gb = &g[b * g_stride..(b + 1) * g_stride];
            let grb = &gr[b * nn..(b + 1) * nn];
            let llr_init_b = &llr_a_init[b * sk..(b + 1) * sk];

            let mut llr_d: Vec<f64> = llr_init_b.iter().map(|v| v.to_f64()).collect();
            let mut llr_a = vec![0.0f64; sk];

            let mut x_re = vec![0.0f64; s];
            let mut x_im = vec![0.0f64; s];
            let mut var_x = vec![0.0f64; n];
            let mut sqrt_v = vec![0.0f64; n];
            let mut gx_re = vec![0.0f64; s];
            let mut gx_im = vec![0.0f64; s];
            let mut m_mat = vec![0.0f64; nn];
            let mut l_inv = vec![0.0f64; nn];
            let mut m_inv = vec![0.0f64; nn];
            let mut a_inv = vec![0.0f64; nn];
            let mut sym_logits = vec![0.0f64; p];

            for _ in 0..num_iter {
                llr_a.copy_from_slice(&llr_d);

                // 1. Soft symbols (x_hat, var_x) from llr_a
                for st in 0..s {
                    let mut max_l = f64::NEG_INFINITY;
                    for (pt, slot) in sym_logits.iter_mut().enumerate() {
                        let mut lg = 0.0f64;
                        for bit in 0..num_bits {
                            let shift = num_bits - 1 - bit;
                            let sign = if ((pt >> shift) & 1) == 1 { 1.0 } else { -1.0 };
                            lg += log_sigmoid(sign * llr_a[st * num_bits + bit]);
                        }
                        *slot = lg;
                        if lg > max_l {
                            max_l = lg;
                        }
                    }
                    let mut sum_w = 0.0f64;
                    let mut mean_re = 0.0f64;
                    let mut mean_im = 0.0f64;
                    for pt in 0..p {
                        let w = (sym_logits[pt] - max_l).exp();
                        sum_w += w;
                        mean_re += w * pts[pt].0;
                        mean_im += w * pts[pt].1;
                    }
                    mean_re /= sum_w;
                    mean_im /= sum_w;
                    let mut v = 0.0f64;
                    for pt in 0..p {
                        let w = (sym_logits[pt] - max_l).exp() / sum_w;
                        let dr = pts[pt].0 - mean_re;
                        let di = pts[pt].1 - mean_im;
                        v += w * (dr * dr + di * di);
                    }
                    x_re[st] = mean_re;
                    x_im[st] = mean_im;
                    var_x[st] = v;
                    var_x[st + s] = v;
                    let sv = v.max(0.0).sqrt();
                    sqrt_v[st] = sv;
                    sqrt_v[st + s] = sv;
                }

                // 2. G @ x_hat
                for i in 0..s {
                    let mut sr = 0.0f64;
                    let mut si = 0.0f64;
                    for j in 0..s {
                        let idx = 2 * (i * s + j);
                        let gr_ij = gb[idx].to_f64();
                        let gi_ij = gb[idx + 1].to_f64();
                        sr += gr_ij * x_re[j] - gi_ij * x_im[j];
                        si += gr_ij * x_im[j] + gi_ij * x_re[j];
                    }
                    gx_re[i] = sr;
                    gx_im[i] = si;
                }

                // 3. A^{-1} = I - G_r S (I + S G_r S)^{-1} S
                for i in 0..n {
                    for j in 0..n {
                        let mut val = sqrt_v[i] * grb[i * n + j].to_f64() * sqrt_v[j];
                        if i == j {
                            val += 1.0;
                        }
                        m_mat[i * n + j] = val;
                    }
                }
                cholesky_lower(&mut m_mat, n);
                invert_lower(&m_mat, &mut l_inv, n);

                // M^{-1} = L^{-T} L^{-1}
                for i in 0..n {
                    for j in 0..n {
                        let mut sum = 0.0f64;
                        let start = i.max(j);
                        for kk in start..n {
                            sum += l_inv[kk * n + i] * l_inv[kk * n + j];
                        }
                        m_inv[i * n + j] = sum;
                    }
                }

                // A^{-1}[i, j] = delta_{ij} - sum_k G_r[i, k] * sqrt_v[k] * M^{-1}[k, j] * sqrt_v[j]
                for i in 0..n {
                    for j in 0..n {
                        let mut sum = 0.0f64;
                        for kk in 0..n {
                            sum += grb[i * n + kk].to_f64() * sqrt_v[kk] * m_inv[kk * n + j];
                        }
                        let mut val = -sum * sqrt_v[j];
                        if i == j {
                            val += 1.0;
                        }
                        a_inv[i * n + j] = val;
                    }
                }

                // 4. For each stream st = 0..s, compute mu, x_hat_new, no_eff, and demap -> llr_d
                for st in 0..s {
                    // mu[st] = sum_j A_inv[st, j] * G_r[j, st]
                    // Note: by complex-to-real symmetry, mu[st] == mu[st + s]
                    let mut mu_r = 0.0f64;
                    let mut mu_i = 0.0f64;
                    let mut num_r = 0.0f64;
                    let mut num_i = 0.0f64;

                    for j in 0..n {
                        let a_r = a_inv[st * n + j];
                        let a_i = a_inv[(st + s) * n + j];
                        mu_r += a_r * grb[j * n + st].to_f64();
                        mu_i += a_i * grb[j * n + (st + s)].to_f64();

                        // y_mf_pic_trans[st, j]:
                        // for j < s: Re(y_mf[j] + g[j, st] * x_hat[st] - gx[j])
                        // for j >= s: Im(y_mf[j-s] + g[j-s, st] * x_hat[st] - gx[j-s])
                        let y_val = if j < s {
                            let idx = 2 * (j * s + st);
                            let gr_js = gb[idx].to_f64();
                            let gi_js = gb[idx + 1].to_f64();
                            ymfb[2 * j].to_f64() + (gr_js * x_re[st] - gi_js * x_im[st]) - gx_re[j]
                        } else {
                            let jj = j - s;
                            let idx = 2 * (jj * s + st);
                            let gr_js = gb[idx].to_f64();
                            let gi_js = gb[idx + 1].to_f64();
                            ymfb[2 * jj + 1].to_f64() + (gr_js * x_im[st] + gi_js * x_re[st])
                                - gx_im[jj]
                        };
                        num_r += a_r * y_val;
                        num_i += a_i * y_val;
                    }

                    let xh_re = num_r / mu_r;
                    let xh_im = num_i / mu_i;
                    let var_eff = mu_r / (1.0 - var_x[st] * mu_r).max(epsilon);
                    let no_eff = 1.0 / var_eff;

                    // Demap (xh_re, xh_im) with no_eff and prior llr_a[st, :]
                    let inv_no = -1.0 / no_eff;
                    for pt in 0..p {
                        let dr = xh_re - pts[pt].0;
                        let di = xh_im - pts[pt].1;
                        let mut z = (dr * dr + di * di) * inv_no;
                        for bit in 0..num_bits {
                            let shift = num_bits - 1 - bit;
                            let sign = if ((pt >> shift) & 1) == 1 { 1.0 } else { -1.0 };
                            z += log_sigmoid(sign * llr_a[st * num_bits + bit]);
                        }
                        sym_logits[pt] = z;
                    }

                    for bit in 0..num_bits {
                        let shift = num_bits - 1 - bit;
                        let mut z0 = f64::NEG_INFINITY;
                        let mut z1 = f64::NEG_INFINITY;
                        for (pt, &val) in sym_logits.iter().enumerate() {
                            if ((pt >> shift) & 1) == 1 {
                                z1 = if maxlog {
                                    z1.max(val)
                                } else {
                                    lse_add(z1, val)
                                };
                            } else {
                                z0 = if maxlog {
                                    z0.max(val)
                                } else {
                                    lse_add(z0, val)
                                };
                            }
                        }
                        llr_d[st * num_bits + bit] = z1 - z0;
                    }
                }
            }

            for i in 0..sk {
                out_b[i] = T::from_f64(llr_d[i] - llr_a[i]);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::philox::complex_normal;

    // QPSK labelled by index bits (MSB first): bit 1 is a negative component.
    const QPSK: [f64; 8] = [1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0];

    /// The matched-filter inputs for `y = H x` with noise variance 1: `y_mf = H^H y`,
    /// `g = H^H H` (complex) and `gr`, its real `[[Re, -Im], [Im, Re]]` form.
    struct Inputs {
        y_mf: Vec<f64>,
        g: Vec<f64>,
        gr: Vec<f64>,
    }

    fn inputs(h: &[f64], sent: &[usize], m: usize, s: usize) -> Inputs {
        let hc = |r: usize, c: usize| (h[2 * (r * s + c)], h[2 * (r * s + c) + 1]);
        let mut y = vec![(0.0, 0.0); m];
        for (r, yr) in y.iter_mut().enumerate() {
            for (c, &i) in sent.iter().enumerate() {
                let ((a, b), (xr, xi)) = (hc(r, c), (QPSK[2 * i], QPSK[2 * i + 1]));
                yr.0 += a * xr - b * xi;
                yr.1 += a * xi + b * xr;
            }
        }
        let (mut y_mf, mut g) = (vec![0.0; 2 * s], vec![0.0; 2 * s * s]);
        for i in 0..s {
            for (r, &(yr, yi)) in y.iter().enumerate() {
                let (a, b) = hc(r, i); // conj(h_ri) = a - jb
                y_mf[2 * i] += a * yr + b * yi;
                y_mf[2 * i + 1] += a * yi - b * yr;
                for j in 0..s {
                    let (c, d) = hc(r, j);
                    g[2 * (i * s + j)] += a * c + b * d;
                    g[2 * (i * s + j) + 1] += a * d - b * c;
                }
            }
        }
        let n = 2 * s;
        let mut gr = vec![0.0; n * n];
        for i in 0..s {
            for j in 0..s {
                let (re, im) = (g[2 * (i * s + j)], g[2 * (i * s + j) + 1]);
                gr[i * n + j] = re;
                gr[i * n + j + s] = -im;
                gr[(i + s) * n + j] = im;
                gr[(i + s) * n + j + s] = re;
            }
        }
        Inputs { y_mf, g, gr }
    }

    #[test]
    fn noiseless_high_snr_extrinsic_llrs_point_to_the_sent_bits() {
        let (m, s, num_bits) = (4, 2, 2);
        let h: Vec<f64> = (0..(m * s) as u64)
            .flat_map(|i| {
                let (re, im) = complex_normal(1, i);
                [f64::from(re) * 5.0, f64::from(im) * 5.0]
            })
            .collect();
        let sent = [2usize, 1];
        let Inputs { y_mf, g, gr } = inputs(&h, &sent, m, s);
        let prior = vec![0.0; s * num_bits];
        for (maxlog, num_iter) in [(true, 1), (false, 1), (false, 3)] {
            let mut llr = vec![0.0; s * num_bits];
            mmse_pic_loop(
                &mut llr, &y_mf, &g, &gr, &prior, &QPSK, 1, s, num_bits, num_iter, maxlog, 1e-4,
            );
            for (st, &i) in sent.iter().enumerate() {
                for bit in 0..num_bits {
                    let one = (i >> (num_bits - 1 - bit)) & 1 == 1;
                    let v = llr[st * num_bits + bit];
                    assert!(
                        v.is_finite() && (v > 0.0) == one && v.abs() > 5.0,
                        "stream {st} bit {bit}: {v} (maxlog={maxlog}, iter={num_iter})"
                    );
                }
            }
        }
    }

    #[test]
    fn each_batch_item_is_detected_on_its_own() {
        let (m, s, num_bits, sk) = (3, 2, 2, 4);
        let channel = |seed| -> Vec<f64> {
            (0..(m * s) as u64)
                .flat_map(|i| {
                    let (re, im) = complex_normal(seed, i);
                    [f64::from(re), f64::from(im)]
                })
                .collect()
        };
        let a = inputs(&channel(2), &[0, 3], m, s);
        let b = inputs(&channel(3), &[1, 2], m, s);
        let prior = [0.4, -1.0, 2.0, 0.0, -0.3, 0.7, 0.0, 1.5];
        let run = |items: &[&Inputs], pr: &[f64]| {
            let y_mf: Vec<f64> = items.iter().flat_map(|x| x.y_mf.clone()).collect();
            let g: Vec<f64> = items.iter().flat_map(|x| x.g.clone()).collect();
            let gr: Vec<f64> = items.iter().flat_map(|x| x.gr.clone()).collect();
            let mut llr = vec![0.0; items.len() * sk];
            mmse_pic_loop(
                &mut llr,
                &y_mf,
                &g,
                &gr,
                pr,
                &QPSK,
                items.len(),
                s,
                num_bits,
                2,
                false,
                1e-4,
            );
            llr
        };
        let both = run(&[&a, &b], &prior);
        assert_eq!(both[..sk], run(&[&a], &prior[..sk])[..]);
        assert_eq!(both[sk..], run(&[&b], &prior[sk..])[..]);
    }
}

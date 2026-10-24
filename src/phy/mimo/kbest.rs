//! K-Best MIMO tree-search detector — readable CPU reference.
//!
//! Follows `KBestDetector._next_layer` in Sionna 2.2.1's `sionna/phy/mimo/detection.py`.
//! Operates on upper-triangular `R` (`[batch, S, S]` real or `[batch, S, S, 2]` complex)
//! and whitened/rotated `y` (`[batch, S]` or `[batch, S, 2]`), returning the `K` shortest
//! path distances `[batch, K]` and symbol indices `[batch, K, S]` (already ordered
//! `0..S` matching `R`'s columns).

use crate::Real;
use rayon::prelude::*;

/// Sequential K-Best tree search across `S` layers (from `S-1` down to `0`).
#[allow(clippy::too_many_arguments)]
pub fn kbest_search<T: Real>(
    out_dists: &mut [T],
    out_inds: &mut [i32],
    y: &[T],
    r: &[T],
    points: &[T],
    batch: usize,
    s: usize,
    k: usize,
    p: usize,
    is_complex: bool,
) {
    let elem = if is_complex { 2 } else { 1 };
    let y_stride = s * elem;
    let r_stride = s * s * elem;
    let pts: Vec<(f64, f64)> = if is_complex {
        (0..p)
            .map(|i| (points[2 * i].to_f64(), points[2 * i + 1].to_f64()))
            .collect()
    } else {
        (0..p).map(|i| (points[i].to_f64(), 0.0)).collect()
    };

    out_dists
        .par_chunks_mut(k)
        .zip(out_inds.par_chunks_mut(k * s))
        .enumerate()
        .for_each(|(b, (dists_b, inds_b))| {
            if b >= batch {
                return;
            }
            let yb = &y[b * y_stride..(b + 1) * y_stride];
            let rb = &r[b * r_stride..(b + 1) * r_stride];

            let mut curr_dists = vec![0.0f64; k];
            let mut curr_inds = vec![0usize; k * s];
            let mut next_dists = vec![0.0f64; k];
            let mut next_inds = vec![0usize; k * s];
            let mut cand_dists = vec![0.0f64; k * p];
            let mut num_paths = 1usize;

            for stream in 0..s {
                let stream_ind = s - 1 - stream;
                let num_cand = num_paths * p;
                let num_paths_next = num_cand.min(k);

                let (ys_re, ys_im) = if is_complex {
                    (yb[2 * stream_ind].to_f64(), yb[2 * stream_ind + 1].to_f64())
                } else {
                    (yb[stream_ind].to_f64(), 0.0)
                };

                let diag_idx = (stream_ind * s + stream_ind) * elem;
                let (rd_re, rd_im) = if is_complex {
                    (rb[diag_idx].to_f64(), rb[diag_idx + 1].to_f64())
                } else {
                    (rb[diag_idx].to_f64(), 0.0)
                };

                for path in 0..num_paths {
                    // Partial interference from already chosen symbols (columns stream_ind+1 .. s-1)
                    let mut part_re = 0.0f64;
                    let mut part_im = 0.0f64;
                    for prev in 0..stream {
                        let col = s - 1 - prev;
                        let r_idx = (stream_ind * s + col) * elem;
                        let sym = pts[curr_inds[path * s + prev]];
                        if is_complex {
                            let r_re = rb[r_idx].to_f64();
                            let r_im = rb[r_idx + 1].to_f64();
                            part_re += r_re * sym.0 - r_im * sym.1;
                            part_im += r_re * sym.1 + r_im * sym.0;
                        } else {
                            part_re += rb[r_idx].to_f64() * sym.0;
                        }
                    }

                    let base_re = ys_re - part_re;
                    let base_im = ys_im - part_im;
                    let prev_d = curr_dists[path];

                    for sym_i in 0..p {
                        let sym = pts[sym_i];
                        let delta = if is_complex {
                            let d_re = base_re - (rd_re * sym.0 - rd_im * sym.1);
                            let d_im = base_im - (rd_re * sym.1 + rd_im * sym.0);
                            d_re * d_re + d_im * d_im
                        } else {
                            let d_re = base_re - rd_re * sym.0;
                            d_re * d_re
                        };
                        cand_dists[path * p + sym_i] = prev_d + delta;
                    }
                }

                // Select the `num_paths_next` smallest distances (sorted ascending)
                let mut order: Vec<usize> = (0..num_cand).collect();
                order.select_nth_unstable_by(num_paths_next - 1, |&a, &b_idx| {
                    cand_dists[a]
                        .total_cmp(&cand_dists[b_idx])
                        .then_with(|| a.cmp(&b_idx))
                });
                let chosen = &mut order[..num_paths_next];
                chosen.sort_by(|&a, &b_idx| {
                    cand_dists[a]
                        .total_cmp(&cand_dists[b_idx])
                        .then_with(|| a.cmp(&b_idx))
                });

                for (out_p, &c_idx) in chosen.iter().enumerate() {
                    let old_path = c_idx / p;
                    let sym_i = c_idx % p;
                    next_dists[out_p] = cand_dists[c_idx];
                    for prev in 0..stream {
                        next_inds[out_p * s + prev] = curr_inds[old_path * s + prev];
                    }
                    next_inds[out_p * s + stream] = sym_i;
                }

                std::mem::swap(&mut curr_dists, &mut next_dists);
                std::mem::swap(&mut curr_inds, &mut next_inds);
                num_paths = num_paths_next;
            }

            // Write outputs with stream axis flipped back to 0..s
            for path in 0..k {
                dists_b[path] = T::from_f64(curr_dists[path]);
                for stream in 0..s {
                    inds_b[path * s + stream] = curr_inds[path * s + (s - 1 - stream)] as i32;
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::philox::complex_normal;

    const QPSK: [f64; 8] = [1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0];

    /// A random complex upper-triangular `R [s, s, 2]`, with a diagonal well away from zero.
    fn upper(seed: u64, s: usize) -> Vec<f64> {
        let mut r = vec![0.0; 2 * s * s];
        for i in 0..s {
            for j in i..s {
                let (re, im) = complex_normal(seed, (i * s + j) as u64);
                let k = 2 * (i * s + j);
                r[k] = f64::from(re) + if i == j { 3.0 } else { 0.0 };
                r[k + 1] = f64::from(im);
            }
        }
        r
    }

    /// `||y - R x||^2` for complex `R` and QPSK indices `idx`.
    fn distance(y: &[f64], r: &[f64], idx: &[i32], s: usize) -> f64 {
        (0..s)
            .map(|i| {
                let (mut re, mut im) = (y[2 * i], y[2 * i + 1]);
                for j in 0..s {
                    let (rr, ri) = (r[2 * (i * s + j)], r[2 * (i * s + j) + 1]);
                    let (xr, xi) = (QPSK[2 * idx[j] as usize], QPSK[2 * idx[j] as usize + 1]);
                    re -= rr * xr - ri * xi;
                    im -= rr * xi + ri * xr;
                }
                re * re + im * im
            })
            .sum()
    }

    #[test]
    fn with_k_equal_to_every_candidate_it_returns_them_all_sorted() {
        let (s, p) = (2, 4);
        let k = p * p;
        let r = upper(1, s);
        let y: Vec<f64> = (0..s as u64)
            .flat_map(|i| {
                let (re, im) = complex_normal(2, i);
                [f64::from(re), f64::from(im)]
            })
            .collect();
        let (mut dists, mut inds) = (vec![0.0; k], vec![0; k * s]);
        kbest_search(&mut dists, &mut inds, &y, &r, &QPSK, 1, s, k, p, true);

        let mut seen = vec![false; k];
        for path in 0..k {
            let idx = &inds[path * s..(path + 1) * s];
            seen[idx[0] as usize * p + idx[1] as usize] = true;
            assert!(
                (dists[path] - distance(&y, &r, idx, s)).abs() < 1e-10,
                "path {path}"
            );
            if path > 0 {
                assert!(dists[path] >= dists[path - 1]);
            }
        }
        assert!(seen.iter().all(|&v| v));
    }

    #[test]
    fn noiseless_complex_and_real_searches_find_the_sent_symbols() {
        // Complex: 3 streams of QPSK, keeping 4 paths.
        let (s, p, k) = (3, 4, 4);
        let r = upper(3, s);
        let sent = [2i32, 0, 3];
        let mut y = vec![0.0; 2 * s];
        for i in 0..s {
            for j in 0..s {
                let (rr, ri) = (r[2 * (i * s + j)], r[2 * (i * s + j) + 1]);
                let (xr, xi) = (QPSK[2 * sent[j] as usize], QPSK[2 * sent[j] as usize + 1]);
                y[2 * i] += rr * xr - ri * xi;
                y[2 * i + 1] += rr * xi + ri * xr;
            }
        }
        let (mut dists, mut inds) = (vec![0.0; k], vec![0; k * s]);
        kbest_search(&mut dists, &mut inds, &y, &r, &QPSK, 1, s, k, p, true);
        assert!(dists[0].abs() < 1e-12);
        assert_eq!(inds[..s], sent);

        // Real: 4-PAM, 4 streams, keeping 2 paths.
        let pam = [-3.0, -1.0, 1.0, 3.0];
        let (s, k) = (4, 2);
        let mut rr = vec![0.0; s * s];
        for i in 0..s {
            for j in i..s {
                let v = f64::from(complex_normal(4, (i * s + j) as u64).0);
                rr[i * s + j] = v + if i == j { 3.0 } else { 0.0 };
            }
        }
        let sent = [3i32, 0, 1, 2];
        let y: Vec<f64> = (0..s)
            .map(|i| (0..s).map(|j| rr[i * s + j] * pam[sent[j] as usize]).sum())
            .collect();
        let (mut dists, mut inds) = (vec![0.0; k], vec![0; k * s]);
        kbest_search(&mut dists, &mut inds, &y, &rr, &pam, 1, s, k, 4, false);
        assert!(dists[0].abs() < 1e-12);
        assert_eq!(inds[..s], sent);
    }
}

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

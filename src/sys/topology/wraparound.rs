//! Hexagonal-grid wraparound distance and closest mirror BS position.
//!
//! Follows `HexGrid.forward` in Sionna 2.2.1's `sionna/sys/topology.py`
//! (and `python/sionna_rs/sys/topology/hex_grid.py`).
//!
//! Each BS cell has 7 images: the base cell plus 6 wraparound mirror grids
//! displaced by `mirror_offsets` (`[7, 2]` in horizontal `(x, y)` coordinates).
//! For each `(ut, bs)` pair, this finds the mirror image minimizing the 2D
//! Euclidean distance `||ut - (bs + offset_m)||_2`, returning `min_dist` and
//! the closest mirror position `closest_pos`.

/// Base grid + 6 surrounding hexagonal mirror grids.
pub const NUM_MIRRORS: usize = 7;

/// Wraparound distances and closest mirror positions for a single UT against
/// all `bs_xy` cells.
///
/// Writes `out_dist` (`[num_bs]`) and `out_pos` (`[num_bs]`) in place.
pub fn hex_wraparound_dist_ut(
    ut: (f64, f64),
    bs_xy: &[(f64, f64)],
    mirror_offsets: &[(f64, f64); NUM_MIRRORS],
    out_dist: &mut [f64],
    out_pos: &mut [(f64, f64)],
) {
    debug_assert_eq!(out_dist.len(), bs_xy.len());
    debug_assert_eq!(out_pos.len(), bs_xy.len());

    let (ux, uy) = ut;
    for (j, &(bx, by)) in bs_xy.iter().enumerate() {
        let mut best_x = bx + mirror_offsets[0].0;
        let mut best_y = by + mirror_offsets[0].1;
        let dx0 = ux - best_x;
        let dy0 = uy - best_y;
        let mut best_d2 = dx0 * dx0 + dy0 * dy0;

        for &(ox, oy) in &mirror_offsets[1..] {
            let mx = bx + ox;
            let my = by + oy;
            let dx = ux - mx;
            let dy = uy - my;
            let d2 = dx * dx + dy * dy;
            if d2 < best_d2 {
                best_d2 = d2;
                best_x = mx;
                best_y = my;
            }
        }

        out_dist[j] = best_d2.sqrt();
        out_pos[j] = (best_x, best_y);
    }
}

/// Reference wraparound distance calculation for all `(ut, bs)` pairs.
///
/// - `ut_xy`: `[num_ut]` UT `(x, y)` coordinates [m];
/// - `bs_xy`: `[num_bs]` BS cell-center `(x, y)` coordinates [m];
/// - `mirror_offsets`: `[7]` base + 6 mirror `(dx, dy)` displacements [m].
///
/// Returns `(min_dist, closest_pos)` flattened in row-major `[num_ut, num_bs]`
/// order.
pub fn hex_wraparound_dist_sample(
    ut_xy: &[(f64, f64)],
    bs_xy: &[(f64, f64)],
    mirror_offsets: &[(f64, f64); NUM_MIRRORS],
) -> (Vec<f64>, Vec<(f64, f64)>) {
    let num_ut = ut_xy.len();
    let num_bs = bs_xy.len();
    let mut min_dist = vec![0.0; num_ut * num_bs];
    let mut closest_pos = vec![(0.0, 0.0); num_ut * num_bs];

    for (i, &ut) in ut_xy.iter().enumerate() {
        let start = i * num_bs;
        let end = start + num_bs;
        hex_wraparound_dist_ut(
            ut,
            bs_xy,
            mirror_offsets,
            &mut min_dist[start..end],
            &mut closest_pos[start..end],
        );
    }

    (min_dist, closest_pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 1-ring hex grid (7 cells) mirror displacements for `cell_radius = 100.0`.
    fn ring1_offsets(r: f64) -> [(f64, f64); NUM_MIRRORS] {
        let s3 = 3.0_f64.sqrt();
        // Matches `HexGrid._get_mirror_displacements` for num_rings = 1 (flat-top).
        let offset_coords = [(0, 0), (3, 0), (1, 2), (-2, 2), (-3, -1), (-1, -3), (2, -2)];
        let mut out = [(0.0, 0.0); NUM_MIRRORS];
        for (i, (c0, c1)) in offset_coords.into_iter().enumerate() {
            let x = 1.5 * r * f64::from(c0);
            let y = s3 * r * (f64::from(c1) + 0.5 * f64::from(c0 & 1));
            out[i] = (x, y);
        }
        out
    }

    #[test]
    fn base_image_wins_when_ut_is_near_bs() {
        let offsets = ring1_offsets(100.0);
        let bs = [(0.0, 0.0), (150.0, 50.0 * 3.0_f64.sqrt())];
        let ut = [(10.0, -5.0)];
        let (dist, pos) = hex_wraparound_dist_sample(&ut, &bs, &offsets);
        assert!((dist[0] - (10.0_f64.hypot(-5.0))).abs() < 1e-12);
        assert_eq!(pos[0], bs[0]);
    }

    #[test]
    fn mirror_image_wins_across_grid_boundary() {
        let offsets = ring1_offsets(100.0);
        // BS at origin; UT near mirror 1's image of the origin.
        let bs = [(0.0, 0.0)];
        let target = offsets[1];
        let ut = [(target.0 - 12.0, target.1 + 5.0)];
        let (dist, pos) = hex_wraparound_dist_sample(&ut, &bs, &offsets);
        assert!((dist[0] - 13.0).abs() < 1e-12, "dist={}", dist[0]);
        assert!((pos[0].0 - target.0).abs() < 1e-12);
        assert!((pos[0].1 - target.1).abs() < 1e-12);
    }

    #[test]
    fn matches_bruteforce_over_multiple_uts_and_bss() {
        let offsets = ring1_offsets(200.0);
        let bs: Vec<(f64, f64)> = (0..7)
            .map(|j| (80.0 * j as f64 - 240.0, 60.0 * ((j % 3) as f64 - 1.0)))
            .collect();
        let ut: Vec<(f64, f64)> = (0..11)
            .map(|i| (110.0 * (i as f64 - 5.0), 95.0 * ((i % 4) as f64 - 1.5)))
            .collect();
        let (dist, pos) = hex_wraparound_dist_sample(&ut, &bs, &offsets);
        for (i, &(ux, uy)) in ut.iter().enumerate() {
            for (j, &(bx, by)) in bs.iter().enumerate() {
                let mut best_d = f64::INFINITY;
                let mut best_p = (0.0, 0.0);
                for &(ox, oy) in &offsets {
                    let p = (bx + ox, by + oy);
                    let d = (ux - p.0).hypot(uy - p.1);
                    if d < best_d {
                        best_d = d;
                        best_p = p;
                    }
                }
                let k = i * bs.len() + j;
                assert!((dist[k] - best_d).abs() < 1e-11);
                assert!((pos[k].0 - best_p.0).abs() < 1e-11);
                assert!((pos[k].1 - best_p.1).abs() < 1e-11);
            }
        }
    }
}

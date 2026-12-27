//! Fused GPU Shoot-and-Bounce specular candidate chain tracer in cutile-rs.
//!
//! Matches `../sb.rs` (`fibonacci_sphere` + specular BVH bounces).

#[cutile::module]
pub mod sb_kernel {
    use cutile::core::*;

    unsafe fn load_f32_indexed<const BLOCK: i32>(
        base: *const f32,
        offs: Tile<i32, { [BLOCK] }>,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let p: PointerTile<*const f32, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*const f32, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*const f32, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*const f32, { [BLOCK] }> = ptrs.offset_tile(offs);
        let loaded: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
            load_ptr_tko(
                ptrs,
                ordering::Weak,
                None::<scope::TileBlock>,
                None,
                None,
                None,
                Latency::<0>,
            )
        };
        loaded.0
    }

    unsafe fn load_i32_indexed<const BLOCK: i32>(
        base: *const i32,
        offs: Tile<i32, { [BLOCK] }>,
    ) -> Tile<i32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let p: PointerTile<*const i32, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*const i32, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*const i32, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*const i32, { [BLOCK] }> = ptrs.offset_tile(offs);
        let loaded: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
            load_ptr_tko(
                ptrs,
                ordering::Weak,
                None::<scope::TileBlock>,
                None,
                None,
                None,
                Latency::<0>,
            )
        };
        loaded.0
    }

    unsafe fn store_i32_indexed<const BLOCK: i32>(
        base: *mut i32,
        offs: Tile<i32, { [BLOCK] }>,
        val: Tile<i32, { [BLOCK] }>,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let p: PointerTile<*mut i32, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*mut i32, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*mut i32, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*mut i32, { [BLOCK] }> = ptrs.offset_tile(offs);
        unsafe {
            store_ptr_tko(
                ptrs,
                val,
                ordering::Weak,
                None::<scope::TileBlock>,
                None,
                None,
                Latency::<0>,
            )
        };
    }

    fn and_b<const BLOCK: i32>(
        a: Tile<bool, { [BLOCK] }>,
        b: Tile<bool, { [BLOCK] }>,
        false_b: Tile<bool, { [BLOCK] }>,
    ) -> Tile<bool, { [BLOCK] }> {
        select(a, b, false_b)
    }

    /// Fused GPU Shoot-and-Bounce specular candidate chain tracer with on-chip
    /// Fibonacci ray generation.
    ///
    /// Traces `num_rays` rays from `(tx_x, tx_y, tx_z)` for `max_depth` specular
    /// bounces through the stackless BVH, writing the hit triangle index (`-1` on
    /// miss) into `out_tris[r_idx * max_depth + depth]`.
    #[cutile::entry(unchecked_accesses = true)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn trace_sb_chains<const BLOCK: i32>(
        out_tris: *mut i32,
        tx_positions: *const f32,
        node_bounds: *const f32,
        node_meta: *const i32,
        tri_v0: *const f32,
        tri_e1: *const f32,
        tri_e2: *const f32,
        inv_num_rays: f32,
        encoded_num_rays: i32,
        num_rays_padded: i32,
        encoded_max_depth: i32,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        // Undo dynamic_count so all input sizes use one cached kernel.
        let num_rays: i32 = encoded_num_rays / 2i32;
        let max_depth: i32 = encoded_max_depth / 2i32;
        let pid: (i32, i32, i32) = get_tile_block_id();
        let r_base: i32 = pid.0 * BLOCK;
        let tx_idx: i32 = pid.1;
        let tx_ray_base: Tile<i32, { [BLOCK] }> = (tx_idx * num_rays_padded).broadcast(shape);
        let lanes: Tile<i32, { [BLOCK] }> = iota(shape);
        let r_idx: Tile<i32, { [BLOCK] }> = r_base.broadcast(shape) + lanes;

        let zero_i: Tile<i32, { [BLOCK] }> = 0i32.broadcast(shape);
        let one_i: Tile<i32, { [BLOCK] }> = 1i32.broadcast(shape);
        let two_i: Tile<i32, { [BLOCK] }> = 2i32.broadcast(shape);
        let three_i: Tile<i32, { [BLOCK] }> = 3i32.broadcast(shape);
        let four_i: Tile<i32, { [BLOCK] }> = 4i32.broadcast(shape);
        let five_i: Tile<i32, { [BLOCK] }> = 5i32.broadcast(shape);
        let six_i: Tile<i32, { [BLOCK] }> = 6i32.broadcast(shape);
        let neg_one: Tile<i32, { [BLOCK] }> = (-1i32).broadcast(shape);

        let zero_f: Tile<f32, { [BLOCK] }> = 0.0f32.broadcast(shape);
        let half_f: Tile<f32, { [BLOCK] }> = 0.5f32.broadcast(shape);
        let one_f: Tile<f32, { [BLOCK] }> = 1.0f32.broadcast(shape);
        let two_f: Tile<f32, { [BLOCK] }> = 2.0f32.broadcast(shape);
        let golden_angle: Tile<f32, { [BLOCK] }> = 2.399_963_1f32.broadcast(shape);
        let t_min_t: Tile<f32, { [BLOCK] }> = 1.0e-3f32.broadcast(shape);
        let t_max_t: Tile<f32, { [BLOCK] }> = 1.0e9f32.broadcast(shape);
        let eps_dir: Tile<f32, { [BLOCK] }> = 1.0e-12f32.broadcast(shape);
        let eps_det: Tile<f32, { [BLOCK] }> = 1.0e-8f32.broadcast(shape);
        let big_inv: Tile<f32, { [BLOCK] }> = 1.0e30f32.broadcast(shape);
        let false_b: Tile<bool, { [BLOCK] }> = lt_tile(zero_i, zero_i);

        let max_d_t: Tile<i32, { [BLOCK] }> = max_depth.broadcast(shape);
        let num_rays_t: Tile<i32, { [BLOCK] }> = num_rays.broadcast(shape);
        let inv_n: Tile<f32, { [BLOCK] }> = inv_num_rays.broadcast(shape);

        let tx_off: Tile<i32, { [BLOCK] }> = (tx_idx * 3i32).broadcast(shape);
        let mut ox: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(tx_positions, tx_off) };
        let mut oy: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(tx_positions, tx_off + one_i) };
        let mut oz: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(tx_positions, tx_off + two_i) };

        let in_bounds: Tile<bool, { [BLOCK] }> = lt_tile(r_idx, num_rays_t);
        let safe_r: Tile<i32, { [BLOCK] }> = select(in_bounds, r_idx, zero_i);
        let idx_f: Tile<f32, { [BLOCK] }> = convert_tile(safe_r);
        let fib_y: Tile<f32, { [BLOCK] }> = one_f - two_f * (idx_f + half_f) * inv_n;
        let fib_r: Tile<f32, { [BLOCK] }> = sqrt(
            max_tile(one_f - fib_y * fib_y, zero_f),
            rounding::NearestEven,
            ftz::Disabled,
        );
        let fib_phi: Tile<f32, { [BLOCK] }> = idx_f * golden_angle;
        let mut dx: Tile<f32, { [BLOCK] }> = fib_r * cos(fib_phi);
        let mut dy: Tile<f32, { [BLOCK] }> = fib_y;
        let mut dz: Tile<f32, { [BLOCK] }> = fib_r * sin(fib_phi);
        let mut alive: Tile<bool, { [BLOCK] }> = in_bounds;

        let mut depth: i32 = 0i32;
        while depth < max_depth {
            let inv_dx: Tile<f32, { [BLOCK] }> =
                select(ge_tile(absf(dx), eps_dir), one_f / dx, big_inv);
            let inv_dy: Tile<f32, { [BLOCK] }> =
                select(ge_tile(absf(dy), eps_dir), one_f / dy, big_inv);
            let inv_dz: Tile<f32, { [BLOCK] }> =
                select(ge_tile(absf(dz), eps_dir), one_f / dz, big_inv);

            let mut best_t: Tile<f32, { [BLOCK] }> = t_max_t;
            let mut best_tri: Tile<i32, { [BLOCK] }> = neg_one;
            let mut cur: Tile<i32, { [BLOCK] }> = select(alive, zero_i, neg_one);

            let init_cnt_t: Tile<f32, { [] }> =
                reduce_sum(select(ge_tile(cur, zero_i), one_f, zero_f), 0i32);
            let mut any_active_f: f32 = tile_to_scalar(init_cnt_t);

            while any_active_f > 0.0f32 {
                let is_active: Tile<bool, { [BLOCK] }> = ge_tile(cur, zero_i);
                let safe_node: Tile<i32, { [BLOCK] }> = select(is_active, cur, zero_i);
                let b_off: Tile<i32, { [BLOCK] }> = safe_node * six_i;

                let minx: Tile<f32, { [BLOCK] }> =
                    unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off) };
                let miny: Tile<f32, { [BLOCK] }> =
                    unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off + one_i) };
                let minz: Tile<f32, { [BLOCK] }> =
                    unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off + two_i) };
                let maxx: Tile<f32, { [BLOCK] }> =
                    unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off + three_i) };
                let maxy: Tile<f32, { [BLOCK] }> =
                    unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off + four_i) };
                let maxz: Tile<f32, { [BLOCK] }> =
                    unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off + five_i) };

                let tx0: Tile<f32, { [BLOCK] }> = (minx - ox) * inv_dx;
                let tx1: Tile<f32, { [BLOCK] }> = (maxx - ox) * inv_dx;
                let ty0: Tile<f32, { [BLOCK] }> = (miny - oy) * inv_dy;
                let ty1: Tile<f32, { [BLOCK] }> = (maxy - oy) * inv_dy;
                let tz0: Tile<f32, { [BLOCK] }> = (minz - oz) * inv_dz;
                let tz1: Tile<f32, { [BLOCK] }> = (maxz - oz) * inv_dz;

                let tmin_x: Tile<f32, { [BLOCK] }> = min_tile(tx0, tx1);
                let tmax_x: Tile<f32, { [BLOCK] }> = max_tile(tx0, tx1);
                let tmin_y: Tile<f32, { [BLOCK] }> = min_tile(ty0, ty1);
                let tmax_y: Tile<f32, { [BLOCK] }> = max_tile(ty0, ty1);
                let tmin_z: Tile<f32, { [BLOCK] }> = min_tile(tz0, tz1);
                let tmax_z: Tile<f32, { [BLOCK] }> = max_tile(tz0, tz1);

                let t_enter: Tile<f32, { [BLOCK] }> =
                    max_tile(max_tile(tmin_x, tmin_y), max_tile(tmin_z, t_min_t));
                let t_exit: Tile<f32, { [BLOCK] }> =
                    min_tile(min_tile(tmax_x, tmax_y), min_tile(tmax_z, best_t));
                let aabb_hit: Tile<bool, { [BLOCK] }> = le_tile(t_enter, t_exit);

                let m_off: Tile<i32, { [BLOCK] }> = safe_node * three_i;
                let meta0: Tile<i32, { [BLOCK] }> =
                    unsafe { load_i32_indexed::<BLOCK>(node_meta, m_off) };
                let meta1: Tile<i32, { [BLOCK] }> =
                    unsafe { load_i32_indexed::<BLOCK>(node_meta, m_off + one_i) };
                let escape: Tile<i32, { [BLOCK] }> =
                    unsafe { load_i32_indexed::<BLOCK>(node_meta, m_off + two_i) };

                let is_leaf: Tile<bool, { [BLOCK] }> =
                    and_b::<BLOCK>(is_active, lt_tile(meta1, zero_i), false_b);
                let is_internal: Tile<bool, { [BLOCK] }> =
                    and_b::<BLOCK>(is_active, ge_tile(meta1, zero_i), false_b);
                let leaf_hit: Tile<bool, { [BLOCK] }> = and_b::<BLOCK>(is_leaf, aabb_hit, false_b);
                let internal_hit: Tile<bool, { [BLOCK] }> =
                    and_b::<BLOCK>(is_internal, aabb_hit, false_b);

                let tri_start: Tile<i32, { [BLOCK] }> = select(leaf_hit, meta0, zero_i);
                let tri_count: Tile<i32, { [BLOCK] }> = select(leaf_hit, zero_i - meta1, zero_i);

                let mut k: i32 = 0i32;
                let leaf_cnt_t: Tile<f32, { [] }> =
                    reduce_sum(select(leaf_hit, one_f, zero_f), 0i32);
                let mut any_tri_f: f32 = tile_to_scalar(leaf_cnt_t);
                while any_tri_f > 0.0f32 {
                    let k_tile: Tile<i32, { [BLOCK] }> = k.broadcast(shape);
                    let do_tri: Tile<bool, { [BLOCK] }> = lt_tile(k_tile, tri_count);
                    let tri_idx: Tile<i32, { [BLOCK] }> =
                        select(do_tri, tri_start + k_tile, zero_i);
                    let t3: Tile<i32, { [BLOCK] }> = tri_idx * three_i;

                    let v0x: Tile<f32, { [BLOCK] }> =
                        unsafe { load_f32_indexed::<BLOCK>(tri_v0, t3) };
                    let v0y: Tile<f32, { [BLOCK] }> =
                        unsafe { load_f32_indexed::<BLOCK>(tri_v0, t3 + one_i) };
                    let v0z: Tile<f32, { [BLOCK] }> =
                        unsafe { load_f32_indexed::<BLOCK>(tri_v0, t3 + two_i) };
                    let e1x: Tile<f32, { [BLOCK] }> =
                        unsafe { load_f32_indexed::<BLOCK>(tri_e1, t3) };
                    let e1y: Tile<f32, { [BLOCK] }> =
                        unsafe { load_f32_indexed::<BLOCK>(tri_e1, t3 + one_i) };
                    let e1z: Tile<f32, { [BLOCK] }> =
                        unsafe { load_f32_indexed::<BLOCK>(tri_e1, t3 + two_i) };
                    let e2x: Tile<f32, { [BLOCK] }> =
                        unsafe { load_f32_indexed::<BLOCK>(tri_e2, t3) };
                    let e2y: Tile<f32, { [BLOCK] }> =
                        unsafe { load_f32_indexed::<BLOCK>(tri_e2, t3 + one_i) };
                    let e2z: Tile<f32, { [BLOCK] }> =
                        unsafe { load_f32_indexed::<BLOCK>(tri_e2, t3 + two_i) };

                    let px: Tile<f32, { [BLOCK] }> = dy * e2z - dz * e2y;
                    let py: Tile<f32, { [BLOCK] }> = dz * e2x - dx * e2z;
                    let pz: Tile<f32, { [BLOCK] }> = dx * e2y - dy * e2x;
                    let det: Tile<f32, { [BLOCK] }> = e1x * px + e1y * py + e1z * pz;
                    let non_par: Tile<bool, { [BLOCK] }> = ge_tile(absf(det), eps_det);
                    let inv_det: Tile<f32, { [BLOCK] }> = one_f / select(non_par, det, one_f);

                    let tvx: Tile<f32, { [BLOCK] }> = ox - v0x;
                    let tvy: Tile<f32, { [BLOCK] }> = oy - v0y;
                    let tvz: Tile<f32, { [BLOCK] }> = oz - v0z;
                    let u: Tile<f32, { [BLOCK] }> = (tvx * px + tvy * py + tvz * pz) * inv_det;

                    let qx: Tile<f32, { [BLOCK] }> = tvy * e1z - tvz * e1y;
                    let qy: Tile<f32, { [BLOCK] }> = tvz * e1x - tvx * e1z;
                    let qz: Tile<f32, { [BLOCK] }> = tvx * e1y - tvy * e1x;
                    let v: Tile<f32, { [BLOCK] }> = (dx * qx + dy * qy + dz * qz) * inv_det;
                    let t: Tile<f32, { [BLOCK] }> = (e2x * qx + e2y * qy + e2z * qz) * inv_det;

                    let h0: Tile<bool, { [BLOCK] }> = and_b::<BLOCK>(do_tri, non_par, false_b);
                    let h1: Tile<bool, { [BLOCK] }> =
                        and_b::<BLOCK>(ge_tile(u, zero_f), le_tile(u, one_f), false_b);
                    let h2: Tile<bool, { [BLOCK] }> =
                        and_b::<BLOCK>(ge_tile(v, zero_f), le_tile(u + v, one_f), false_b);
                    let h3: Tile<bool, { [BLOCK] }> =
                        and_b::<BLOCK>(gt_tile(t, t_min_t), lt_tile(t, best_t), false_b);
                    let hit: Tile<bool, { [BLOCK] }> = and_b::<BLOCK>(
                        and_b::<BLOCK>(h0, h1, false_b),
                        and_b::<BLOCK>(h2, h3, false_b),
                        false_b,
                    );

                    best_t = select(hit, t, best_t);
                    best_tri = select(hit, tri_idx, best_tri);

                    k = k + 1i32;
                    let more: Tile<bool, { [BLOCK] }> = lt_tile(k.broadcast(shape), tri_count);
                    let more_cnt_t: Tile<f32, { [] }> =
                        reduce_sum(select(more, one_f, zero_f), 0i32);
                    any_tri_f = tile_to_scalar(more_cnt_t);
                }

                let next_active: Tile<i32, { [BLOCK] }> = select(internal_hit, cur + one_i, escape);
                cur = select(is_active, next_active, neg_one);

                let act_cnt_t: Tile<f32, { [] }> =
                    reduce_sum(select(ge_tile(cur, zero_i), one_f, zero_f), 0i32);
                any_active_f = tile_to_scalar(act_cnt_t);
            }

            let has_hit: Tile<bool, { [BLOCK] }> =
                and_b::<BLOCK>(alive, ge_tile(best_tri, zero_i), false_b);
            let out_off: Tile<i32, { [BLOCK] }> =
                (tx_ray_base + r_idx) * max_d_t + depth.broadcast(shape);
            unsafe {
                store_i32_indexed::<BLOCK>(out_tris, out_off, select(has_hit, best_tri, neg_one));
            }

            if depth + 1i32 < max_depth {
                let safe_tri: Tile<i32, { [BLOCK] }> = select(has_hit, best_tri, zero_i);
                let t3: Tile<i32, { [BLOCK] }> = safe_tri * three_i;
                let e1x: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(tri_e1, t3) };
                let e1y: Tile<f32, { [BLOCK] }> =
                    unsafe { load_f32_indexed::<BLOCK>(tri_e1, t3 + one_i) };
                let e1z: Tile<f32, { [BLOCK] }> =
                    unsafe { load_f32_indexed::<BLOCK>(tri_e1, t3 + two_i) };
                let e2x: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(tri_e2, t3) };
                let e2y: Tile<f32, { [BLOCK] }> =
                    unsafe { load_f32_indexed::<BLOCK>(tri_e2, t3 + one_i) };
                let e2z: Tile<f32, { [BLOCK] }> =
                    unsafe { load_f32_indexed::<BLOCK>(tri_e2, t3 + two_i) };

                let nx_raw: Tile<f32, { [BLOCK] }> = e1y * e2z - e1z * e2y;
                let ny_raw: Tile<f32, { [BLOCK] }> = e1z * e2x - e1x * e2z;
                let nz_raw: Tile<f32, { [BLOCK] }> = e1x * e2y - e1y * e2x;
                let len2: Tile<f32, { [BLOCK] }> =
                    nx_raw * nx_raw + ny_raw * ny_raw + nz_raw * nz_raw;
                let safe_len: Tile<f32, { [BLOCK] }> = sqrt(
                    select(gt_tile(len2, zero_f), len2, one_f),
                    rounding::NearestEven,
                    ftz::Disabled,
                );
                let inv_len: Tile<f32, { [BLOCK] }> = one_f / safe_len;
                let nux: Tile<f32, { [BLOCK] }> = nx_raw * inv_len;
                let nuy: Tile<f32, { [BLOCK] }> = ny_raw * inv_len;
                let nuz: Tile<f32, { [BLOCK] }> = nz_raw * inv_len;

                let d_dot_n: Tile<f32, { [BLOCK] }> = dx * nux + dy * nuy + dz * nuz;
                let flip: Tile<bool, { [BLOCK] }> = gt_tile(d_dot_n, zero_f);
                let nox: Tile<f32, { [BLOCK] }> = select(flip, zero_f - nux, nux);
                let noy: Tile<f32, { [BLOCK] }> = select(flip, zero_f - nuy, nuy);
                let noz: Tile<f32, { [BLOCK] }> = select(flip, zero_f - nuz, nuz);

                let two_dot: Tile<f32, { [BLOCK] }> = two_f * (dx * nox + dy * noy + dz * noz);
                ox = ox + dx * best_t;
                oy = oy + dy * best_t;
                oz = oz + dz * best_t;
                dx = dx - two_dot * nox;
                dy = dy - two_dot * noy;
                dz = dz - two_dot * noz;
                alive = has_hit;
            }

            depth = depth + 1i32;
        }
    }
}

//! Stackless BVH ray-tracing kernels (`trace_closest` and `trace_occluded`) in cutile-rs.
//!
//! Matches `../bvh.rs` (`trace_closest_ray` and `trace_occluded_ray`).
//!
//! Uses pre-order DFS node layout with `escape_idx` (`node_meta: [num_nodes, 3]`):
//! - internal node `i`: `[left_child, right_child, escape_idx]` (`left_child == i + 1`,
//!   `right_child >= 0`);
//! - leaf node `i`: `[tri_start, -tri_count, escape_idx]` (`-tri_count < 0`).
//!
//! Traversal state per ray is a single `cur: Tile<i32, { [BLOCK] }>` register (no local
//! stack array), advancing `cur = cur + 1` on internal AABB hit and `cur = escape_idx`
//! on miss or after a leaf, terminating when `cur == -1` across all lanes.

#[cutile::module]
pub mod bvh_kernel {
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

    unsafe fn store_f32_indexed<const BLOCK: i32>(
        base: *mut f32,
        offs: Tile<i32, { [BLOCK] }>,
        val: Tile<f32, { [BLOCK] }>,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let p: PointerTile<*mut f32, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*mut f32, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*mut f32, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*mut f32, { [BLOCK] }> = ptrs.offset_tile(offs);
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

    unsafe fn store_u8_indexed<const BLOCK: i32>(
        base: *mut u8,
        offs: Tile<i32, { [BLOCK] }>,
        val: Tile<u8, { [BLOCK] }>,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let p: PointerTile<*mut u8, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*mut u8, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*mut u8, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*mut u8, { [BLOCK] }> = ptrs.offset_tile(offs);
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

    fn safe_inv<const BLOCK: i32>(d: Tile<f32, { [BLOCK] }>) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let eps: Tile<f32, { [BLOCK] }> = constant(1.0e-30f32, shape);
        let big: Tile<f32, { [BLOCK] }> = constant(1.0e30f32, shape);
        let nonzero: Tile<bool, { [BLOCK] }> = ge_tile(absf(d), eps);
        let safe_d: Tile<f32, { [BLOCK] }> = select(nonzero, d, one);
        let fallback: Tile<f32, { [BLOCK] }> = select(lt_tile(d, zero), zero - big, big);
        select(nonzero, one / safe_d, fallback)
    }

    /// Closest-hit stackless BVH traversal for `BLOCK` rays per block.
    #[cutile::entry()]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn trace_closest<const BLOCK: i32>(
        out_t: *mut f32,
        out_uv: *mut f32,
        out_ids: *mut i32,
        out_normal: *mut f32,
        ray_orig: *const f32,
        ray_dir: *const f32,
        node_bounds: *const f32,
        node_meta: *const i32,
        tri_v0: *const f32,
        tri_e1: *const f32,
        tri_e2: *const f32,
        tri_ids: *const i32,
        t_min: f32,
        t_max: f32,
    ) {
        let b0: i32 = get_tile_block_id().0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];

        let zero_i: Tile<i32, { [BLOCK] }> = constant(0i32, shape);
        let one_i: Tile<i32, { [BLOCK] }> = constant(1i32, shape);
        let two_i: Tile<i32, { [BLOCK] }> = constant(2i32, shape);
        let three_i: Tile<i32, { [BLOCK] }> = constant(3i32, shape);
        let four_i: Tile<i32, { [BLOCK] }> = constant(4i32, shape);
        let five_i: Tile<i32, { [BLOCK] }> = constant(5i32, shape);
        let six_i: Tile<i32, { [BLOCK] }> = constant(6i32, shape);
        let neg_one: Tile<i32, { [BLOCK] }> = constant(-1i32, shape);
        let false_b: Tile<bool, { [BLOCK] }> = lt_tile(one_i, zero_i);

        let zero_f: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one_f: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let inf_f: Tile<f32, { [BLOCK] }> = constant(f32::INFINITY, shape);
        let eps_det: Tile<f32, { [BLOCK] }> = constant(1.0e-12f32, shape);
        let t_min_t: Tile<f32, { [BLOCK] }> = t_min.broadcast(shape);
        let t_max_t: Tile<f32, { [BLOCK] }> = t_max.broadcast(shape);

        let r_idx: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let r3: Tile<i32, { [BLOCK] }> = r_idx * three_i;
        let ox: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(ray_orig, r3) };
        let oy: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(ray_orig, r3 + one_i) };
        let oz: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(ray_orig, r3 + two_i) };
        let dx: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(ray_dir, r3) };
        let dy: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(ray_dir, r3 + one_i) };
        let dz: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(ray_dir, r3 + two_i) };

        let inv_dx: Tile<f32, { [BLOCK] }> = safe_inv::<BLOCK>(dx);
        let inv_dy: Tile<f32, { [BLOCK] }> = safe_inv::<BLOCK>(dy);
        let inv_dz: Tile<f32, { [BLOCK] }> = safe_inv::<BLOCK>(dz);

        let mut cur: Tile<i32, { [BLOCK] }> = zero_i;
        let mut best_t: Tile<f32, { [BLOCK] }> = t_max_t;
        let mut best_u: Tile<f32, { [BLOCK] }> = zero_f;
        let mut best_v: Tile<f32, { [BLOCK] }> = zero_f;
        let mut best_tri: Tile<i32, { [BLOCK] }> = neg_one;

        let mut any_active_f: f32 = 1.0f32;
        while any_active_f > 0.0f32 {
            let is_active: Tile<bool, { [BLOCK] }> = ge_tile(cur, zero_i);
            let safe_cur: Tile<i32, { [BLOCK] }> = select(is_active, cur, zero_i);

            // Load node AABB [min_x, min_y, min_z, max_x, max_y, max_z].
            let b_off: Tile<i32, { [BLOCK] }> = safe_cur * six_i;
            let bmin_x: Tile<f32, { [BLOCK] }> =
                unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off) };
            let bmin_y: Tile<f32, { [BLOCK] }> =
                unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off + one_i) };
            let bmin_z: Tile<f32, { [BLOCK] }> =
                unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off + two_i) };
            let bmax_x: Tile<f32, { [BLOCK] }> =
                unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off + three_i) };
            let bmax_y: Tile<f32, { [BLOCK] }> =
                unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off + four_i) };
            let bmax_z: Tile<f32, { [BLOCK] }> =
                unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off + five_i) };

            let tx0: Tile<f32, { [BLOCK] }> = (bmin_x - ox) * inv_dx;
            let tx1: Tile<f32, { [BLOCK] }> = (bmax_x - ox) * inv_dx;
            let ty0: Tile<f32, { [BLOCK] }> = (bmin_y - oy) * inv_dy;
            let ty1: Tile<f32, { [BLOCK] }> = (bmax_y - oy) * inv_dy;
            let tz0: Tile<f32, { [BLOCK] }> = (bmin_z - oz) * inv_dz;
            let tz1: Tile<f32, { [BLOCK] }> = (bmax_z - oz) * inv_dz;

            let t_enter: Tile<f32, { [BLOCK] }> = max_tile(
                max_tile(t_min_t, min_tile(tx0, tx1)),
                max_tile(min_tile(ty0, ty1), min_tile(tz0, tz1)),
            );
            let t_exit: Tile<f32, { [BLOCK] }> = min_tile(
                min_tile(best_t, max_tile(tx0, tx1)),
                min_tile(max_tile(ty0, ty1), max_tile(tz0, tz1)),
            );
            let aabb_hit: Tile<bool, { [BLOCK] }> = le_tile(t_enter, t_exit);

            // Load node metadata [left_or_start, right_or_neg_cnt, escape].
            let m_off: Tile<i32, { [BLOCK] }> = safe_cur * three_i;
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

            // Intersect triangles for any active lane at a hit leaf.
            let mut k: i32 = 0i32;
            let leaf_cnt_t: Tile<f32, { [] }> = reduce_sum(select(leaf_hit, one_f, zero_f), 0i32);
            let mut any_tri_f: f32 = tile_to_scalar(leaf_cnt_t);
            while any_tri_f > 0.0f32 {
                let k_tile: Tile<i32, { [BLOCK] }> = k.broadcast(shape);
                let do_tri: Tile<bool, { [BLOCK] }> = lt_tile(k_tile, tri_count);
                let tri_idx: Tile<i32, { [BLOCK] }> = select(do_tri, tri_start + k_tile, zero_i);
                let t3: Tile<i32, { [BLOCK] }> = tri_idx * three_i;

                let v0x: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(tri_v0, t3) };
                let v0y: Tile<f32, { [BLOCK] }> =
                    unsafe { load_f32_indexed::<BLOCK>(tri_v0, t3 + one_i) };
                let v0z: Tile<f32, { [BLOCK] }> =
                    unsafe { load_f32_indexed::<BLOCK>(tri_v0, t3 + two_i) };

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

                // Möller–Trumbore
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
                best_u = select(hit, u, best_u);
                best_v = select(hit, v, best_v);
                best_tri = select(hit, tri_idx, best_tri);

                k = k + 1i32;
                let more: Tile<bool, { [BLOCK] }> = lt_tile(k.broadcast(shape), tri_count);
                let more_cnt_t: Tile<f32, { [] }> = reduce_sum(select(more, one_f, zero_f), 0i32);
                any_tri_f = tile_to_scalar(more_cnt_t);
            }

            // Stackless advance: internal hit -> cur + 1, else -> escape.
            let next_active: Tile<i32, { [BLOCK] }> = select(internal_hit, cur + one_i, escape);
            cur = select(is_active, next_active, neg_one);

            let act_cnt_t: Tile<f32, { [] }> =
                reduce_sum(select(ge_tile(cur, zero_i), one_f, zero_f), 0i32);
            any_active_f = tile_to_scalar(act_cnt_t);
        }

        // Write outputs once per ray.
        let has_hit: Tile<bool, { [BLOCK] }> = ge_tile(best_tri, zero_i);
        let safe_tri: Tile<i32, { [BLOCK] }> = select(has_hit, best_tri, zero_i);
        let t2: Tile<i32, { [BLOCK] }> = safe_tri * two_i;
        let t3: Tile<i32, { [BLOCK] }> = safe_tri * three_i;

        let obj_id: Tile<i32, { [BLOCK] }> = select(
            has_hit,
            unsafe { load_i32_indexed::<BLOCK>(tri_ids, t2) },
            neg_one,
        );
        let prim_id: Tile<i32, { [BLOCK] }> = select(
            has_hit,
            unsafe { load_i32_indexed::<BLOCK>(tri_ids, t2 + one_i) },
            neg_one,
        );

        let e1x: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(tri_e1, t3) };
        let e1y: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(tri_e1, t3 + one_i) };
        let e1z: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(tri_e1, t3 + two_i) };
        let e2x: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(tri_e2, t3) };
        let e2y: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(tri_e2, t3 + one_i) };
        let e2z: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(tri_e2, t3 + two_i) };

        let nx_raw: Tile<f32, { [BLOCK] }> = e1y * e2z - e1z * e2y;
        let ny_raw: Tile<f32, { [BLOCK] }> = e1z * e2x - e1x * e2z;
        let nz_raw: Tile<f32, { [BLOCK] }> = e1x * e2y - e1y * e2x;
        let len2: Tile<f32, { [BLOCK] }> = nx_raw * nx_raw + ny_raw * ny_raw + nz_raw * nz_raw;
        let has_n: Tile<bool, { [BLOCK] }> = gt_tile(len2, zero_f);
        let safe_len: Tile<f32, { [BLOCK] }> = sqrt(
            select(has_n, len2, one_f),
            rounding::NearestEven,
            ftz::Disabled,
        );
        let inv_len: Tile<f32, { [BLOCK] }> = select(
            and_b::<BLOCK>(has_hit, has_n, false_b),
            one_f / safe_len,
            zero_f,
        );

        let r2: Tile<i32, { [BLOCK] }> = r_idx * two_i;
        unsafe {
            store_f32_indexed::<BLOCK>(out_t, r_idx, select(has_hit, best_t, inf_f));
            store_f32_indexed::<BLOCK>(out_uv, r2, select(has_hit, best_u, zero_f));
            store_f32_indexed::<BLOCK>(out_uv, r2 + one_i, select(has_hit, best_v, zero_f));
            store_i32_indexed::<BLOCK>(out_ids, r2, obj_id);
            store_i32_indexed::<BLOCK>(out_ids, r2 + one_i, prim_id);
            store_f32_indexed::<BLOCK>(out_normal, r3, nx_raw * inv_len);
            store_f32_indexed::<BLOCK>(out_normal, r3 + one_i, ny_raw * inv_len);
            store_f32_indexed::<BLOCK>(out_normal, r3 + two_i, nz_raw * inv_len);
        }
    }

    /// Any-hit occlusion stackless BVH traversal for `BLOCK` rays per block.
    #[cutile::entry()]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn trace_occluded<const BLOCK: i32>(
        out_occ: *mut u8,
        ray_orig: *const f32,
        ray_dir: *const f32,
        node_bounds: *const f32,
        node_meta: *const i32,
        tri_v0: *const f32,
        tri_e1: *const f32,
        tri_e2: *const f32,
        t_min: f32,
        t_max: f32,
    ) {
        let b0: i32 = get_tile_block_id().0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];

        let zero_i: Tile<i32, { [BLOCK] }> = constant(0i32, shape);
        let one_i: Tile<i32, { [BLOCK] }> = constant(1i32, shape);
        let two_i: Tile<i32, { [BLOCK] }> = constant(2i32, shape);
        let three_i: Tile<i32, { [BLOCK] }> = constant(3i32, shape);
        let four_i: Tile<i32, { [BLOCK] }> = constant(4i32, shape);
        let five_i: Tile<i32, { [BLOCK] }> = constant(5i32, shape);
        let six_i: Tile<i32, { [BLOCK] }> = constant(6i32, shape);
        let neg_one: Tile<i32, { [BLOCK] }> = constant(-1i32, shape);
        let false_b: Tile<bool, { [BLOCK] }> = lt_tile(one_i, zero_i);

        let zero_f: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one_f: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let eps_det: Tile<f32, { [BLOCK] }> = constant(1.0e-12f32, shape);
        let t_min_t: Tile<f32, { [BLOCK] }> = t_min.broadcast(shape);
        let t_max_t: Tile<f32, { [BLOCK] }> = t_max.broadcast(shape);
        let zero_u8: Tile<u8, { [BLOCK] }> = constant(0u8, shape);
        let one_u8: Tile<u8, { [BLOCK] }> = constant(1u8, shape);

        let r_idx: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let r3: Tile<i32, { [BLOCK] }> = r_idx * three_i;
        let ox: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(ray_orig, r3) };
        let oy: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(ray_orig, r3 + one_i) };
        let oz: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(ray_orig, r3 + two_i) };
        let dx: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(ray_dir, r3) };
        let dy: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(ray_dir, r3 + one_i) };
        let dz: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(ray_dir, r3 + two_i) };

        let inv_dx: Tile<f32, { [BLOCK] }> = safe_inv::<BLOCK>(dx);
        let inv_dy: Tile<f32, { [BLOCK] }> = safe_inv::<BLOCK>(dy);
        let inv_dz: Tile<f32, { [BLOCK] }> = safe_inv::<BLOCK>(dz);

        let mut cur: Tile<i32, { [BLOCK] }> = zero_i;
        let mut occluded: Tile<i32, { [BLOCK] }> = zero_i;

        let mut any_active_f: f32 = 1.0f32;
        while any_active_f > 0.0f32 {
            let is_active: Tile<bool, { [BLOCK] }> = ge_tile(cur, zero_i);
            let safe_cur: Tile<i32, { [BLOCK] }> = select(is_active, cur, zero_i);

            let b_off: Tile<i32, { [BLOCK] }> = safe_cur * six_i;
            let bmin_x: Tile<f32, { [BLOCK] }> =
                unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off) };
            let bmin_y: Tile<f32, { [BLOCK] }> =
                unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off + one_i) };
            let bmin_z: Tile<f32, { [BLOCK] }> =
                unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off + two_i) };
            let bmax_x: Tile<f32, { [BLOCK] }> =
                unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off + three_i) };
            let bmax_y: Tile<f32, { [BLOCK] }> =
                unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off + four_i) };
            let bmax_z: Tile<f32, { [BLOCK] }> =
                unsafe { load_f32_indexed::<BLOCK>(node_bounds, b_off + five_i) };

            let tx0: Tile<f32, { [BLOCK] }> = (bmin_x - ox) * inv_dx;
            let tx1: Tile<f32, { [BLOCK] }> = (bmax_x - ox) * inv_dx;
            let ty0: Tile<f32, { [BLOCK] }> = (bmin_y - oy) * inv_dy;
            let ty1: Tile<f32, { [BLOCK] }> = (bmax_y - oy) * inv_dy;
            let tz0: Tile<f32, { [BLOCK] }> = (bmin_z - oz) * inv_dz;
            let tz1: Tile<f32, { [BLOCK] }> = (bmax_z - oz) * inv_dz;

            let t_enter: Tile<f32, { [BLOCK] }> = max_tile(
                max_tile(t_min_t, min_tile(tx0, tx1)),
                max_tile(min_tile(ty0, ty1), min_tile(tz0, tz1)),
            );
            let t_exit: Tile<f32, { [BLOCK] }> = min_tile(
                min_tile(t_max_t, max_tile(tx0, tx1)),
                min_tile(max_tile(ty0, ty1), max_tile(tz0, tz1)),
            );
            let aabb_hit: Tile<bool, { [BLOCK] }> = le_tile(t_enter, t_exit);

            let m_off: Tile<i32, { [BLOCK] }> = safe_cur * three_i;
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
            let mut tri_count: Tile<i32, { [BLOCK] }> = select(leaf_hit, zero_i - meta1, zero_i);

            let mut k: i32 = 0i32;
            let leaf_cnt_t: Tile<f32, { [] }> = reduce_sum(select(leaf_hit, one_f, zero_f), 0i32);
            let mut any_tri_f: f32 = tile_to_scalar(leaf_cnt_t);
            while any_tri_f > 0.0f32 {
                let k_tile: Tile<i32, { [BLOCK] }> = k.broadcast(shape);
                let do_tri: Tile<bool, { [BLOCK] }> = lt_tile(k_tile, tri_count);
                let tri_idx: Tile<i32, { [BLOCK] }> = select(do_tri, tri_start + k_tile, zero_i);
                let t3: Tile<i32, { [BLOCK] }> = tri_idx * three_i;

                let v0x: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(tri_v0, t3) };
                let v0y: Tile<f32, { [BLOCK] }> =
                    unsafe { load_f32_indexed::<BLOCK>(tri_v0, t3 + one_i) };
                let v0z: Tile<f32, { [BLOCK] }> =
                    unsafe { load_f32_indexed::<BLOCK>(tri_v0, t3 + two_i) };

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
                    and_b::<BLOCK>(gt_tile(t, t_min_t), lt_tile(t, t_max_t), false_b);
                let hit: Tile<bool, { [BLOCK] }> = and_b::<BLOCK>(
                    and_b::<BLOCK>(h0, h1, false_b),
                    and_b::<BLOCK>(h2, h3, false_b),
                    false_b,
                );

                occluded = select(hit, one_i, occluded);
                tri_count = select(hit, zero_i, tri_count);

                k = k + 1i32;
                let more: Tile<bool, { [BLOCK] }> = lt_tile(k.broadcast(shape), tri_count);
                let more_cnt_t: Tile<f32, { [] }> = reduce_sum(select(more, one_f, zero_f), 0i32);
                any_tri_f = tile_to_scalar(more_cnt_t);
            }

            let still_active: Tile<bool, { [BLOCK] }> =
                and_b::<BLOCK>(is_active, eq_tile(occluded, zero_i), false_b);
            let next_active: Tile<i32, { [BLOCK] }> = select(internal_hit, cur + one_i, escape);
            cur = select(still_active, next_active, neg_one);

            let act_cnt_t: Tile<f32, { [] }> =
                reduce_sum(select(ge_tile(cur, zero_i), one_f, zero_f), 0i32);
            any_active_f = tile_to_scalar(act_cnt_t);
        }

        let occ_u8: Tile<u8, { [BLOCK] }> = select(ne_tile(occluded, zero_i), one_u8, zero_u8);
        unsafe { store_u8_indexed::<BLOCK>(out_occ, r_idx, occ_u8) };
    }
}

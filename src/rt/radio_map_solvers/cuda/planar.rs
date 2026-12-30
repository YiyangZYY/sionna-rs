//! Fused multi-bounce specular planar radio-map kernel in cutile-rs.
//!
//! Matches `../planar.rs` (`trace_planar_ray`).

#[cutile::module]
pub mod planar_radio_map_kernel {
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

    unsafe fn load_i64_indexed<const BLOCK: i32>(
        base: *const i64,
        offs: Tile<i32, { [BLOCK] }>,
    ) -> Tile<i64, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let p: PointerTile<*const i64, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*const i64, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*const i64, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*const i64, { [BLOCK] }> = ptrs.offset_tile(offs);
        let loaded: (Tile<i64, { [BLOCK] }>, Token) = unsafe {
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

    unsafe fn store_i64_indexed<const BLOCK: i32>(
        base: *mut i64,
        offs: Tile<i32, { [BLOCK] }>,
        val: Tile<i64, { [BLOCK] }>,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let p: PointerTile<*mut i64, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*mut i64, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*mut i64, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*mut i64, { [BLOCK] }> = ptrs.offset_tile(offs);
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

    /// Fused multi-bounce specular planar radio-map kernel with on-chip Fibonacci
    /// ray generation (zero `ray_orig`/`ray_dir` memory traffic).
    #[cutile::entry(unchecked_accesses = true)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn trace_radio_map_planar<const BLOCK: i32>(
        out_cells: *mut i32,
        out_contribs: *mut f32,
        tx_positions: *const f32,
        ray_power: *const f32,
        obj_refl: *const f32,
        node_bounds: *const f32,
        node_meta: *const i32,
        tri_v0: *const f32,
        tri_e1: *const f32,
        tri_e2: *const f32,
        tri_ids: *const i32,
        plane_params: *const f32,
        encoded_nx: i32,
        encoded_ny: i32,
        encoded_max_depth: i32,
        encoded_max_obj_id: i32,
        encoded_iso_power: i32,
        encoded_num_rays: i32,
        num_rays_padded: i32,
        coeff: f32,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        // Undo dynamic_count so all input sizes use one cached kernel.
        let nx: i32 = encoded_nx / 2i32;
        let ny: i32 = encoded_ny / 2i32;
        let max_depth: i32 = encoded_max_depth / 2i32;
        let max_obj_id: i32 = encoded_max_obj_id / 2i32;
        let iso_power: i32 = encoded_iso_power / 2i32;
        let num_rays: i32 = encoded_num_rays / 2i32;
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
        let eps_den: Tile<f32, { [BLOCK] }> = 1.0e-6f32.broadcast(shape);
        let min_cos: Tile<f32, { [BLOCK] }> = 1.0e-2f32.broadcast(shape);
        let big_inv: Tile<f32, { [BLOCK] }> = 1.0e30f32.broadcast(shape);
        let min_pow: Tile<f32, { [BLOCK] }> = 1.0e-12f32.broadcast(shape);
        let false_b: Tile<bool, { [BLOCK] }> = lt_tile(zero_i, zero_i);
        let true_b: Tile<bool, { [BLOCK] }> = ge_tile(zero_i, zero_i);

        let nx_t: Tile<i32, { [BLOCK] }> = nx.broadcast(shape);
        let ny_t: Tile<i32, { [BLOCK] }> = ny.broadcast(shape);
        let sink_buckets: Tile<i32, { [BLOCK] }> = 4096i32.broadcast(shape);
        let sink_off: Tile<i32, { [BLOCK] }> = r_idx - (r_idx / sink_buckets) * sink_buckets;
        let sink_cell: Tile<i32, { [BLOCK] }> = (nx * ny).broadcast(shape) + sink_off;
        let max_d_t: Tile<i32, { [BLOCK] }> = max_depth.broadcast(shape);
        let max_oid_t: Tile<i32, { [BLOCK] }> = max_obj_id.broadcast(shape);
        let num_rays_t: Tile<i32, { [BLOCK] }> = num_rays.broadcast(shape);
        let coeff_t: Tile<f32, { [BLOCK] }> = coeff.broadcast(shape);

        let pcx: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(plane_params, zero_i) };
        let pcy: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(plane_params, one_i) };
        let pcz: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(plane_params, two_i) };
        let pux: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(plane_params, three_i) };
        let puy: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(plane_params, four_i) };
        let puz: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(plane_params, five_i) };
        let pvx: Tile<f32, { [BLOCK] }> = unsafe { load_f32_indexed::<BLOCK>(plane_params, six_i) };
        let pvy: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(plane_params, 7i32.broadcast(shape)) };
        let pvz: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(plane_params, 8i32.broadcast(shape)) };
        let pnx: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(plane_params, 9i32.broadcast(shape)) };
        let pny: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(plane_params, 10i32.broadcast(shape)) };
        let pnz: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(plane_params, 11i32.broadcast(shape)) };
        let inv_cs_x: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(plane_params, 12i32.broadcast(shape)) };
        let inv_cs_y: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(plane_params, 13i32.broadcast(shape)) };
        let half_sx: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(plane_params, 14i32.broadcast(shape)) };
        let half_sy: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(plane_params, 15i32.broadcast(shape)) };
        let tx_off: Tile<i32, { [BLOCK] }> = (tx_idx * 3i32).broadcast(shape);
        let mut ox: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(tx_positions, tx_off) };
        let mut oy: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(tx_positions, tx_off + one_i) };
        let mut oz: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(tx_positions, tx_off + two_i) };
        let inv_n: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(plane_params, 16i32.broadcast(shape)) };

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

        let mut power: Tile<f32, { [BLOCK] }> = if iso_power != 0i32 {
            select(in_bounds, one_f, zero_f)
        } else {
            select(
                in_bounds,
                unsafe { load_f32_indexed::<BLOCK>(ray_power, tx_ray_base + safe_r) },
                zero_f,
            )
        };
        let mut alive: Tile<bool, { [BLOCK] }> =
            and_b::<BLOCK>(in_bounds, gt_tile(power, min_pow), false_b);

        let mut depth: i32 = 0i32;
        while depth <= max_depth {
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

            if depth >= 1i32 {
                let denom: Tile<f32, { [BLOCK] }> = dx * pnx + dy * pny + dz * pnz;
                let abs_den: Tile<f32, { [BLOCK] }> = absf(denom);
                let non_par_p: Tile<bool, { [BLOCK] }> = gt_tile(abs_den, eps_den);
                let safe_den: Tile<f32, { [BLOCK] }> = select(non_par_p, denom, one_f);
                let t_plane: Tile<f32, { [BLOCK] }> =
                    ((pcx - ox) * pnx + (pcy - oy) * pny + (pcz - oz) * pnz) / safe_den;

                let before_geom: Tile<bool, { [BLOCK] }> =
                    select(lt_tile(best_tri, zero_i), true_b, lt_tile(t_plane, best_t));
                let plane_ok: Tile<bool, { [BLOCK] }> = and_b::<BLOCK>(
                    and_b::<BLOCK>(alive, non_par_p, false_b),
                    and_b::<BLOCK>(gt_tile(t_plane, t_min_t), before_geom, false_b),
                    false_b,
                );

                let ix_pt: Tile<f32, { [BLOCK] }> = ox + dx * t_plane - pcx;
                let iy_pt: Tile<f32, { [BLOCK] }> = oy + dy * t_plane - pcy;
                let iz_pt: Tile<f32, { [BLOCK] }> = oz + dz * t_plane - pcz;
                let loc_x: Tile<f32, { [BLOCK] }> = ix_pt * pux + iy_pt * puy + iz_pt * puz;
                let loc_y: Tile<f32, { [BLOCK] }> = ix_pt * pvx + iy_pt * pvy + iz_pt * pvz;

                let fx: Tile<f32, { [BLOCK] }> = floor((loc_x + half_sx) * inv_cs_x);
                let fy: Tile<f32, { [BLOCK] }> = floor((loc_y + half_sy) * inv_cs_y);
                let ix: Tile<i32, { [BLOCK] }> = convert_tile(fx);
                let iy: Tile<i32, { [BLOCK] }> = convert_tile(fy);

                let in_x: Tile<bool, { [BLOCK] }> =
                    and_b::<BLOCK>(ge_tile(ix, zero_i), lt_tile(ix, nx_t), false_b);
                let in_y: Tile<bool, { [BLOCK] }> =
                    and_b::<BLOCK>(ge_tile(iy, zero_i), lt_tile(iy, ny_t), false_b);
                let in_grid: Tile<bool, { [BLOCK] }> =
                    and_b::<BLOCK>(plane_ok, and_b::<BLOCK>(in_x, in_y, false_b), false_b);

                let cell_idx: Tile<i32, { [BLOCK] }> = select(in_grid, iy * nx_t + ix, sink_cell);
                let cos_inc: Tile<f32, { [BLOCK] }> = max_tile(abs_den, min_cos);
                let contrib: Tile<f32, { [BLOCK] }> =
                    select(in_grid, coeff_t * power / cos_inc, zero_f);

                let out_off: Tile<i32, { [BLOCK] }> =
                    (tx_ray_base + r_idx) * max_d_t + (depth - 1i32).broadcast(shape);
                unsafe {
                    store_i32_indexed::<BLOCK>(out_cells, out_off, cell_idx);
                    store_f32_indexed::<BLOCK>(out_contribs, out_off, contrib);
                }
            }

            if depth < max_depth {
                let safe_tri: Tile<i32, { [BLOCK] }> = select(has_hit, best_tri, zero_i);
                let t2: Tile<i32, { [BLOCK] }> = safe_tri * two_i;
                let t3: Tile<i32, { [BLOCK] }> = safe_tri * three_i;
                let raw_oid: Tile<i32, { [BLOCK] }> =
                    unsafe { load_i32_indexed::<BLOCK>(tri_ids, t2) };
                let clamped_oid: Tile<i32, { [BLOCK] }> = select(
                    and_b::<BLOCK>(
                        ge_tile(raw_oid, zero_i),
                        le_tile(raw_oid, max_oid_t),
                        false_b,
                    ),
                    raw_oid,
                    zero_i,
                );
                let refl: Tile<f32, { [BLOCK] }> =
                    unsafe { load_f32_indexed::<BLOCK>(obj_refl, clamped_oid) };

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
                power = select(has_hit, power * refl, zero_f);
                alive = and_b::<BLOCK>(has_hit, gt_tile(power, min_pow), false_b);
            }

            depth = depth + 1i32;
        }
    }
    /// One pass over compacted live rays. Clamp input rows in the final block
    /// so unpadded inputs from PyTorch stay valid. Only outputs are padded.
    #[cutile::entry(unchecked_accesses = true)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn project_planar_cells<const BLOCK: i32>(
        indices: *mut i64,
        contributions: *mut f32,
        origins: *const f32,
        dirs: *const f32,
        next_hit: *const f32,
        power: *const f32,
        sites: *const i64,
        center: *const f32,
        rotation: *const f32,
        cell_size: *const f32,
        encoded_rays: i32,
        encoded_num_tx: i32,
        encoded_nx: i32,
        encoded_ny: i32,
        encoded_buckets: i32,
        coefficient: f32,
        min_cos: f32,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let pid: (i32, i32, i32) = get_tile_block_id();
        let lanes: Tile<i32, { [BLOCK] }> = iota(shape);
        let row: Tile<i32, { [BLOCK] }> = (pid.0 * BLOCK).broadcast(shape) + lanes;
        let zero: Tile<i32, { [BLOCK] }> = 0i32.broadcast(shape);
        let one: Tile<i32, { [BLOCK] }> = 1i32.broadcast(shape);
        let two: Tile<i32, { [BLOCK] }> = 2i32.broadcast(shape);
        let zero_f: Tile<f32, { [BLOCK] }> = 0.0f32.broadcast(shape);
        let false_b: Tile<bool, { [BLOCK] }> = lt_tile(zero, zero);
        let n: Tile<i32, { [BLOCK] }> = (encoded_rays / 2i32).broadcast(shape);
        let tx: Tile<i32, { [BLOCK] }> = (encoded_num_tx / 2i32).broadcast(shape);
        let nx: Tile<i32, { [BLOCK] }> = (encoded_nx / 2i32).broadcast(shape);
        let ny: Tile<i32, { [BLOCK] }> = (encoded_ny / 2i32).broadcast(shape);
        let buckets: Tile<i32, { [BLOCK] }> = (encoded_buckets / 2i32).broadcast(shape);
        let safe: Tile<i32, { [BLOCK] }> = min_tile(row, n - one);
        let offset: Tile<i32, { [BLOCK] }> = safe * 3i32.broadcast(shape);
        let ox = unsafe { load_f32_indexed::<BLOCK>(origins, offset) };
        let oy = unsafe { load_f32_indexed::<BLOCK>(origins, offset + one) };
        let oz = unsafe { load_f32_indexed::<BLOCK>(origins, offset + two) };
        let dx = unsafe { load_f32_indexed::<BLOCK>(dirs, offset) };
        let dy = unsafe { load_f32_indexed::<BLOCK>(dirs, offset + one) };
        let dz = unsafe { load_f32_indexed::<BLOCK>(dirs, offset + two) };
        let cx = unsafe { load_f32_indexed::<BLOCK>(center, zero) };
        let cy = unsafe { load_f32_indexed::<BLOCK>(center, one) };
        let cz = unsafe { load_f32_indexed::<BLOCK>(center, two) };
        let normal_x = unsafe { load_f32_indexed::<BLOCK>(rotation, two) };
        let normal_y = unsafe { load_f32_indexed::<BLOCK>(rotation, 5i32.broadcast(shape)) };
        let normal_z = unsafe { load_f32_indexed::<BLOCK>(rotation, 8i32.broadcast(shape)) };
        let cosine = dx * normal_x + dy * normal_y + dz * normal_z;
        let incidence = absf(cosine);
        let nonparallel = gt_tile(incidence, 1e-6f32.broadcast(shape));
        let denom = select(nonparallel, cosine, 1.0f32.broadcast(shape));
        let distance = ((cx - ox) * normal_x + (cy - oy) * normal_y + (cz - oz) * normal_z) / denom;
        let stop = unsafe { load_f32_indexed::<BLOCK>(next_hit, safe) };
        let segment = and_b::<BLOCK>(
            gt_tile(distance, 1e-3f32.broadcast(shape)),
            lt_tile(distance, stop),
            false_b,
        );
        let crosses = and_b::<BLOCK>(nonparallel, segment, false_b);

        let px = ox + distance * dx - cx;
        let py = oy + distance * dy - cy;
        let pz = oz + distance * dz - cz;
        let ux = unsafe { load_f32_indexed::<BLOCK>(rotation, zero) };
        let uy = unsafe { load_f32_indexed::<BLOCK>(rotation, 3i32.broadcast(shape)) };
        let uz = unsafe { load_f32_indexed::<BLOCK>(rotation, 6i32.broadcast(shape)) };
        let vx = unsafe { load_f32_indexed::<BLOCK>(rotation, one) };
        let vy = unsafe { load_f32_indexed::<BLOCK>(rotation, 4i32.broadcast(shape)) };
        let vz = unsafe { load_f32_indexed::<BLOCK>(rotation, 7i32.broadcast(shape)) };
        let sx = unsafe { load_f32_indexed::<BLOCK>(cell_size, zero) };
        let sy = unsafe { load_f32_indexed::<BLOCK>(cell_size, one) };
        let width: Tile<f32, { [BLOCK] }> = convert_tile(nx);
        let height: Tile<f32, { [BLOCK] }> = convert_tile(ny);
        let x = (px * ux + py * uy + pz * uz) / sx + width * 0.5f32.broadcast(shape);
        let y = (px * vx + py * vy + pz * vz) / sy + height * 0.5f32.broadcast(shape);
        let in_x = and_b::<BLOCK>(ge_tile(x, zero_f), lt_tile(x, width), false_b);
        let in_y = and_b::<BLOCK>(ge_tile(y, zero_f), lt_tile(y, height), false_b);
        let inside = and_b::<BLOCK>(in_x, in_y, false_b);
        let ix: Tile<i32, { [BLOCK] }> = convert_tile(floor(select(in_x, x, zero_f)));
        let iy: Tile<i32, { [BLOCK] }> = convert_tile(floor(select(in_y, y, zero_f)));

        let site = unsafe { load_i64_indexed::<BLOCK>(sites, safe) };
        let num_tx: Tile<i64, { [BLOCK] }> = exti(tx);
        let zero64: Tile<i64, { [BLOCK] }> = exti(zero);
        let valid_tx = and_b::<BLOCK>(ge_tile(site, zero64), lt_tile(site, num_tx), false_b);
        let valid = and_b::<BLOCK>(and_b::<BLOCK>(crosses, inside, false_b), valid_tx, false_b);
        let nx64: Tile<i64, { [BLOCK] }> = exti(nx);
        let ny64: Tile<i64, { [BLOCK] }> = exti(ny);
        let ix64: Tile<i64, { [BLOCK] }> = exti(ix);
        let iy64: Tile<i64, { [BLOCK] }> = exti(iy);
        let cell = (select(valid_tx, site, zero64) * ny64 + iy64) * nx64 + ix64;
        let sink: Tile<i64, { [BLOCK] }> = exti(row - (row / buckets) * buckets);
        let value = unsafe { load_f32_indexed::<BLOCK>(power, safe) };
        let contribution =
            coefficient.broadcast(shape) * value / max_tile(incidence, min_cos.broadcast(shape));
        unsafe {
            store_i64_indexed::<BLOCK>(indices, row, select(valid, cell, sink));
            store_f32_indexed::<BLOCK>(contributions, row, select(valid, contribution, zero_f));
        }
    }
}

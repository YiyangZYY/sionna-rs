//! Fused serving-BS selection and geometry SIR/SINR as a cutile-rs kernel.
//!
//! Matches `../metrics.rs` (`geometry_sinr_sample`). Each kernel block
//! processes `BLOCK` UTs in parallel over `num_bs` base stations:
//! 1. Finds `serving_idx = argmax(rx_power_dbm)` (first index wins ties);
//! 2. Computes `max_rel` of `(rx_b - rx_serving) * DB_TO_NEPER` over all
//!    `b != serving_idx` (and `(noise - rx_serving) * DB_TO_NEPER` when
//!    `HAS_NOISE == 1` and `noise` is finite);
//! 3. Accumulates `sum_exp = sum exp(rel - max_rel)` and writes
//!    `sinr_db = -NEPER_TO_DB * (max_rel + ln(sum_exp))`.

#[cutile::module]
pub mod metrics_kernel {
    use cutile::core::*;

    unsafe fn load_row_f32<const BLOCK: i32>(
        base: *const f32,
        stride: i32,
        col: i32,
        b0: i32,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b_idx: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = b_idx * stride.broadcast(shape) + col.broadcast(shape);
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

    unsafe fn load_vec_f32<const BLOCK: i32>(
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

    unsafe fn store_vec_f32<const BLOCK: i32>(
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

    unsafe fn store_vec_i32<const BLOCK: i32>(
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

    #[cutile::entry()]
    pub unsafe fn geometry_sinr<const BLOCK: i32, const HAS_NOISE: i32>(
        out_serving: *mut i32,
        out_sinr_db: *mut f32,
        rx_power_dbm: *const f32,
        noise_power_dbm: *const f32,
        encoded_num_bs: i32,
    ) {
        let num_bs: i32 = encoded_num_bs / 2i32;
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let b0: i32 = block_id.0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);

        let zero_f: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one_f: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let neg_huge: Tile<f32, { [BLOCK] }> = constant(-1.0e30f32, shape);
        let neg_half_huge: Tile<f32, { [BLOCK] }> = constant(-0.5e30f32, shape);
        let db_to_neper: Tile<f32, { [BLOCK] }> = constant(0.230_258_51f32, shape);
        let neper_to_db: Tile<f32, { [BLOCK] }> = constant(4.342_944_8f32, shape);

        // 1. Serving BS: argmax over 0..num_bs (first index wins ties).
        let mut best_rx: Tile<f32, { [BLOCK] }> =
            unsafe { load_row_f32::<BLOCK>(rx_power_dbm, num_bs, 0i32, b0) };
        let mut serving: Tile<i32, { [BLOCK] }> = constant(0i32, shape);
        for bs in 1i32..num_bs {
            let rx: Tile<f32, { [BLOCK] }> =
                unsafe { load_row_f32::<BLOCK>(rx_power_dbm, num_bs, bs, b0) };
            let better: Tile<bool, { [BLOCK] }> = lt_tile(best_rx, rx);
            best_rx = select(better, rx, best_rx);
            serving = select(better, bs.broadcast(shape), serving);
        }

        // 2. Maximum relative power in nepers across non-serving BSs (+ noise).
        let mut max_rel: Tile<f32, { [BLOCK] }> = neg_huge;
        if HAS_NOISE == 1i32 {
            let noise: Tile<f32, { [BLOCK] }> =
                unsafe { load_vec_f32::<BLOCK>(noise_power_dbm, offs) };
            let noise_rel: Tile<f32, { [BLOCK] }> = (noise - best_rx) * db_to_neper;
            let noise_valid: Tile<bool, { [BLOCK] }> = lt_tile(neg_half_huge, noise);
            max_rel = select(noise_valid, max_tile(max_rel, noise_rel), max_rel);
        }
        for bs in 0i32..num_bs {
            let rx: Tile<f32, { [BLOCK] }> =
                unsafe { load_row_f32::<BLOCK>(rx_power_dbm, num_bs, bs, b0) };
            let rel: Tile<f32, { [BLOCK] }> = (rx - best_rx) * db_to_neper;
            let is_srv: Tile<bool, { [BLOCK] }> = eq_tile(serving, bs.broadcast(shape));
            let cand: Tile<f32, { [BLOCK] }> = select(is_srv, neg_huge, rel);
            max_rel = max_tile(max_rel, cand);
        }

        // 3. Log-sum-exp over non-serving BSs (+ noise).
        let mut sum_exp: Tile<f32, { [BLOCK] }> = zero_f;
        if HAS_NOISE == 1i32 {
            let noise: Tile<f32, { [BLOCK] }> =
                unsafe { load_vec_f32::<BLOCK>(noise_power_dbm, offs) };
            let noise_rel: Tile<f32, { [BLOCK] }> = (noise - best_rx) * db_to_neper;
            let noise_valid: Tile<bool, { [BLOCK] }> = lt_tile(neg_half_huge, noise);
            let term: Tile<f32, { [BLOCK] }> =
                select(noise_valid, exp(noise_rel - max_rel), zero_f);
            sum_exp = sum_exp + term;
        }
        for bs in 0i32..num_bs {
            let rx: Tile<f32, { [BLOCK] }> =
                unsafe { load_row_f32::<BLOCK>(rx_power_dbm, num_bs, bs, b0) };
            let rel: Tile<f32, { [BLOCK] }> = (rx - best_rx) * db_to_neper;
            let is_srv: Tile<bool, { [BLOCK] }> = eq_tile(serving, bs.broadcast(shape));
            let term: Tile<f32, { [BLOCK] }> = select(is_srv, zero_f, exp(rel - max_rel));
            sum_exp = sum_exp + term;
        }

        let has_denom: Tile<bool, { [BLOCK] }> = lt_tile(neg_half_huge, max_rel);
        let tiny_f: Tile<f32, { [BLOCK] }> = constant(1.0e-30f32, shape);
        let safe_sum: Tile<f32, { [BLOCK] }> = max_tile(sum_exp, tiny_f);
        let finite_sinr: Tile<f32, { [BLOCK] }> = zero_f - neper_to_db * (max_rel + log(safe_sum));
        let pos_inf: Tile<f32, { [BLOCK] }> = one_f / zero_f;
        let sinr_db: Tile<f32, { [BLOCK] }> = select(has_denom, finite_sinr, pos_inf);

        unsafe {
            store_vec_i32::<BLOCK>(out_serving, offs, serving);
            store_vec_f32::<BLOCK>(out_sinr_db, offs, sinr_db);
        }
    }
}

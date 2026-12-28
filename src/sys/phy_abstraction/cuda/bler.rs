//! Fused PHY-abstraction BLER lookup and TB BLER as a cutile-rs kernel.
//!
//! Matches `../bler.rs` (`phy_get_bler_sample`). Each kernel block processes
//! `BLOCK` independent samples in parallel:
//! 1. Converts linear `sinr_eff` to dB (`10 * ln(sinr_eff) / ln(10)`);
//! 2. Quantizes `sinr_db` and `cb_size` to grid indices (round-half-to-even,
//!    clamped to `[0, len - 1]`);
//! 3. Gathers `cbler` from the flat `[num_cat, num_tables, num_mcs, num_cbs, num_snr]`
//!    table;
//! 4. Computes `tbler = 1 - (1 - cbler)^num_cb` while preserving `+inf`
//!    sentinels for uncalibrated rows.

#[cutile::module]
pub mod bler_kernel {
    use cutile::core::*;

    unsafe fn load_f32<const BLOCK: i32>(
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

    unsafe fn load_i32<const BLOCK: i32>(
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

    unsafe fn store_f32<const BLOCK: i32>(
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

    /// Round non-negative `x` (already clamped to `[0, max_idx]`) to nearest
    /// integer with ties to even, matching `torch.round`.
    fn round_ties_even_nonneg<const BLOCK: i32>(
        x: Tile<f32, { [BLOCK] }>,
    ) -> Tile<i32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let half: Tile<f32, { [BLOCK] }> = constant(0.5f32, shape);
        let one_i: Tile<i32, { [BLOCK] }> = constant(1i32, shape);
        let zero_i: Tile<i32, { [BLOCK] }> = constant(0i32, shape);

        let xp: Tile<f32, { [BLOCK] }> = x + half;
        let n: Tile<i32, { [BLOCK] }> = convert_tile(xp);
        let n_f: Tile<f32, { [BLOCK] }> = convert_tile(n);
        let is_half: Tile<bool, { [BLOCK] }> = eq_tile(xp, n_f);
        let is_odd: Tile<bool, { [BLOCK] }> = eq_tile(andi(n, one_i), one_i);
        let sub_one: Tile<i32, { [BLOCK] }> =
            select(is_half, select(is_odd, one_i, zero_i), zero_i);
        n - sub_one
    }

    #[cutile::entry()]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn phy_get_bler<const BLOCK: i32>(
        out_cbler: *mut f32,
        out_tbler: *mut f32,
        mcs_index: *const i32,
        mcs_table_index: *const i32,
        mcs_category: *const i32,
        cb_size: *const i32,
        num_cb: *const i32,
        sinr_eff: *const f32,
        bler_table: *const f32,
        encoded_num_cat: i32,
        encoded_num_tables: i32,
        encoded_num_mcs: i32,
        encoded_num_cbs: i32,
        encoded_num_snr: i32,
        snr_min: f32,
        inv_snr_delta: f32,
        cbs_min: f32,
        inv_cbs_delta: f32,
    ) {
        // Odd launch scalars keep the same cache key for every input size.
        let num_cat: i32 = encoded_num_cat / 2i32;
        let num_tables: i32 = encoded_num_tables / 2i32;
        let num_mcs: i32 = encoded_num_mcs / 2i32;
        let num_cbs: i32 = encoded_num_cbs / 2i32;
        let num_snr: i32 = encoded_num_snr / 2i32;
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let b0: i32 = block_id.0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);

        let zero_f: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one_f: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let tiny_f: Tile<f32, { [BLOCK] }> = constant(1.0e-30f32, shape);
        let neper_to_db: Tile<f32, { [BLOCK] }> = constant(4.342_944_8f32, shape);
        let zero_i: Tile<i32, { [BLOCK] }> = constant(0i32, shape);
        let one_i: Tile<i32, { [BLOCK] }> = constant(1i32, shape);

        let mcs_i: Tile<i32, { [BLOCK] }> = unsafe { load_i32::<BLOCK>(mcs_index, offs) };
        let tbl_i: Tile<i32, { [BLOCK] }> = unsafe { load_i32::<BLOCK>(mcs_table_index, offs) };
        let cat_i: Tile<i32, { [BLOCK] }> = unsafe { load_i32::<BLOCK>(mcs_category, offs) };
        let cbs_i: Tile<i32, { [BLOCK] }> = unsafe { load_i32::<BLOCK>(cb_size, offs) };
        let ncb_i: Tile<i32, { [BLOCK] }> = unsafe { load_i32::<BLOCK>(num_cb, offs) };
        let sinr: Tile<f32, { [BLOCK] }> = unsafe { load_f32::<BLOCK>(sinr_eff, offs) };

        // 1. Quantize linear SINR -> dB -> SNR grid index.
        let sinr_pos: Tile<f32, { [BLOCK] }> = max_tile(sinr, tiny_f);
        let snr_db: Tile<f32, { [BLOCK] }> = log(sinr_pos) * neper_to_db;
        let snr_max_f: f32 = convert_scalar(num_snr - 1i32);
        let snr_scaled: Tile<f32, { [BLOCK] }> =
            (snr_db - snr_min.broadcast(shape)) * inv_snr_delta.broadcast(shape);
        let snr_clamped: Tile<f32, { [BLOCK] }> =
            min_tile(max_tile(snr_scaled, zero_f), snr_max_f.broadcast(shape));
        let snr_idx: Tile<i32, { [BLOCK] }> = select(
            lt_tile(zero_f, sinr),
            round_ties_even_nonneg::<BLOCK>(snr_clamped),
            zero_i,
        );

        // 2. Quantize CBS -> CBS grid index.
        let cbs_f: Tile<f32, { [BLOCK] }> = convert_tile(cbs_i);
        let cbs_max_f: f32 = convert_scalar(num_cbs - 1i32);
        let cbs_scaled: Tile<f32, { [BLOCK] }> =
            (cbs_f - cbs_min.broadcast(shape)) * inv_cbs_delta.broadcast(shape);
        let cbs_clamped: Tile<f32, { [BLOCK] }> =
            min_tile(max_tile(cbs_scaled, zero_f), cbs_max_f.broadcast(shape));
        let cbs_idx: Tile<i32, { [BLOCK] }> = round_ties_even_nonneg::<BLOCK>(cbs_clamped);

        // 3. Clamp table selectors and gather cbler.
        let cat: Tile<i32, { [BLOCK] }> =
            min_tile(max_tile(cat_i, zero_i), (num_cat - 1i32).broadcast(shape));
        let tbl: Tile<i32, { [BLOCK] }> = min_tile(
            max_tile(tbl_i - one_i, zero_i),
            (num_tables - 1i32).broadcast(shape),
        );
        let mcs: Tile<i32, { [BLOCK] }> =
            min_tile(max_tile(mcs_i, zero_i), (num_mcs - 1i32).broadcast(shape));

        let mut flat: Tile<i32, { [BLOCK] }> = cat * num_tables.broadcast(shape) + tbl;
        flat = flat * num_mcs.broadcast(shape) + mcs;
        flat = flat * num_cbs.broadcast(shape) + cbs_idx;
        flat = flat * num_snr.broadcast(shape) + snr_idx;

        let cbler: Tile<f32, { [BLOCK] }> = unsafe { load_f32::<BLOCK>(bler_table, flat) };

        // 4. TB BLER = 1 - (1 - cbler)^num_cb, preserving +inf sentinels (cbler > 1).
        let ncb_pos: Tile<i32, { [BLOCK] }> = max_tile(ncb_i, zero_i);
        let ncb_f: Tile<f32, { [BLOCK] }> = convert_tile(ncb_pos);
        let one_minus: Tile<f32, { [BLOCK] }> = max_tile(one_f - cbler, tiny_f);
        let tbler_mid: Tile<f32, { [BLOCK] }> = one_f - exp(ncb_f * log(one_minus));

        let is_inf: Tile<bool, { [BLOCK] }> = lt_tile(one_f, cbler);
        let is_zero_cb: Tile<bool, { [BLOCK] }> = eq_tile(ncb_pos, zero_i);
        let is_one: Tile<bool, { [BLOCK] }> = eq_tile(cbler, one_f);
        let is_nonpos: Tile<bool, { [BLOCK] }> = lt_tile(cbler, tiny_f);

        let tbler_finite: Tile<f32, { [BLOCK] }> = select(
            is_zero_cb,
            zero_f,
            select(is_one, one_f, select(is_nonpos, zero_f, tbler_mid)),
        );
        let tbler: Tile<f32, { [BLOCK] }> = select(is_inf, cbler, tbler_finite);

        unsafe {
            store_f32::<BLOCK>(out_cbler, offs, cbler);
            store_f32::<BLOCK>(out_tbler, offs, tbler);
        }
    }
}

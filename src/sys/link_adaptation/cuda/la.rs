//! Fused cutile-rs CUDA kernels for link adaptation (OLLA update and ILLA MCS selection).
//!
//! Matches `../la.rs` (`olla_update_sample` and `illa_select_from_tbler`).
//! Each block processes `BLOCK` users completely in registers.

#[cutile::module]
pub mod la_kernel {
    use cutile::core::*;

    unsafe fn load_1d_f32<const BLOCK: i32>(base: *const f32, b0: i32) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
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

    unsafe fn load_1d_i32<const BLOCK: i32>(base: *const i32, b0: i32) -> Tile<i32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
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

    unsafe fn store_1d_f32<const BLOCK: i32>(base: *mut f32, b0: i32, val: Tile<f32, { [BLOCK] }>) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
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

    unsafe fn store_1d_i32<const BLOCK: i32>(base: *mut i32, b0: i32, val: Tile<i32, { [BLOCK] }>) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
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

    unsafe fn load_row_f32<const BLOCK: i32>(
        base: *const f32,
        stride: i32,
        elem: i32,
        b0: i32,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b_idx: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = b_idx * stride.broadcast(shape) + elem.broadcast(shape);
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

    /// Fused OLLA state update for `rows` users (padded to a multiple of `BLOCK`).
    ///
    /// Computes updated `out_offset` [dB], `out_sinr_eff_db_last` [dB], and
    /// `out_sinr_eff_lin` (`10^((sinr_db - offset) / 10)`) in a single pass.
    #[cutile::entry()]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn olla_update<const BLOCK: i32>(
        out_offset: *mut f32,
        out_sinr_eff_db_last: *mut f32,
        out_sinr_eff_lin: *mut f32,
        offset: *const f32,
        harq_feedback: *const i32,
        sinr_eff: *const f32,
        sinr_eff_db_last: *const f32,
        delta_up: f32,
        delta_down: f32,
        offset_min: f32,
        offset_max: f32,
    ) {
        let b0: i32 = get_tile_block_id().0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];

        let zero_f: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let tiny_f: Tile<f32, { [BLOCK] }> = constant(1.0e-30f32, shape);
        let zero_i: Tile<i32, { [BLOCK] }> = constant(0i32, shape);
        let one_i: Tile<i32, { [BLOCK] }> = constant(1i32, shape);
        // 10 / ln(10) and ln(10) / 10
        let c_10_over_ln10: Tile<f32, { [BLOCK] }> = constant(4.3429448f32, shape);
        let c_ln10_over_10: Tile<f32, { [BLOCK] }> = constant(0.23025851f32, shape);

        let d_up: Tile<f32, { [BLOCK] }> = delta_up.broadcast(shape);
        let d_down: Tile<f32, { [BLOCK] }> = delta_down.broadcast(shape);
        let off_min: Tile<f32, { [BLOCK] }> = offset_min.broadcast(shape);
        let off_max: Tile<f32, { [BLOCK] }> = offset_max.broadcast(shape);

        let off: Tile<f32, { [BLOCK] }> = unsafe { load_1d_f32::<BLOCK>(offset, b0) };
        let fb: Tile<i32, { [BLOCK] }> = unsafe { load_1d_i32::<BLOCK>(harq_feedback, b0) };
        let sinr: Tile<f32, { [BLOCK] }> = unsafe { load_1d_f32::<BLOCK>(sinr_eff, b0) };
        let db_last: Tile<f32, { [BLOCK] }> = unsafe { load_1d_f32::<BLOCK>(sinr_eff_db_last, b0) };

        let is_ack: Tile<bool, { [BLOCK] }> = eq_tile(fb, one_i);
        let is_nack: Tile<bool, { [BLOCK] }> = eq_tile(fb, zero_i);
        let raw_off: Tile<f32, { [BLOCK] }> =
            select(is_ack, off - d_down, select(is_nack, off + d_up, off));
        let new_off: Tile<f32, { [BLOCK] }> = min_tile(max_tile(raw_off, off_min), off_max);

        let has_sinr: Tile<bool, { [BLOCK] }> = lt_tile(zero_f, sinr);
        let sinr_db: Tile<f32, { [BLOCK] }> = c_10_over_ln10 * log(max_tile(sinr, tiny_f));
        let new_db_last: Tile<f32, { [BLOCK] }> = select(has_sinr, sinr_db, db_last);

        let sinr_eff_lin: Tile<f32, { [BLOCK] }> = exp((new_db_last - new_off) * c_ln10_over_10);

        unsafe { store_1d_f32::<BLOCK>(out_offset, b0, new_off) };
        unsafe { store_1d_f32::<BLOCK>(out_sinr_eff_db_last, b0, new_db_last) };
        unsafe { store_1d_f32::<BLOCK>(out_sinr_eff_lin, b0, sinr_eff_lin) };
    }

    /// Fused ILLA MCS selection from `[rows, num_mcs]` TBLER values.
    ///
    /// Finds the highest MCS index with `tbler <= bler_target` (or falls back
    /// to the lowest available MCS with `0 <= tbler <= 1`), assigning
    /// `(fill_mcs_value, -1)` to unscheduled users (`num_allocated_re <= 0`).
    #[cutile::entry()]
    pub unsafe fn illa_select<const BLOCK: i32>(
        out_mcs: *mut i32,
        out_lowest_mcs: *mut i32,
        tbler_per_mcs: *const f32,
        num_allocated_re: *const i32,
        encoded_num_mcs: i32,
        bler_target: f32,
        encoded_fill_hi: i32,
        encoded_fill_lo: i32,
    ) {
        // Odd launch scalars keep the same cache key for every input size.
        let num_mcs: i32 = encoded_num_mcs / 2i32;
        let fill_hi: i32 = encoded_fill_hi / 2i32 - 32768i32;
        let fill_mcs_value: i32 = fill_hi * 65536i32 + encoded_fill_lo / 2i32;
        let b0: i32 = get_tile_block_id().0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];

        let zero_f: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one_f: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let zero_i: Tile<i32, { [BLOCK] }> = constant(0i32, shape);
        let neg_one: Tile<i32, { [BLOCK] }> = constant(-1i32, shape);
        let target: Tile<f32, { [BLOCK] }> = bler_target.broadcast(shape);
        let fill_v: Tile<i32, { [BLOCK] }> = fill_mcs_value.broadcast(shape);

        let re: Tile<i32, { [BLOCK] }> = unsafe { load_1d_i32::<BLOCK>(num_allocated_re, b0) };

        let mut best_mcs: Tile<i32, { [BLOCK] }> = neg_one;
        let mut lowest_mcs: Tile<i32, { [BLOCK] }> = neg_one;

        for m in 0i32..num_mcs {
            let tbler: Tile<f32, { [BLOCK] }> =
                unsafe { load_row_f32::<BLOCK>(tbler_per_mcs, num_mcs, m, b0) };
            let m_tile: Tile<i32, { [BLOCK] }> = m.broadcast(shape);

            // tbler <= bler_target  <=>  bler_target >= tbler
            let meets_target: Tile<bool, { [BLOCK] }> = ge_tile(target, tbler);
            best_mcs = select(meets_target, m_tile, best_mcs);

            // First m where 0 <= tbler <= 1
            let is_unset: Tile<bool, { [BLOCK] }> = eq_tile(lowest_mcs, neg_one);
            let ge_zero: Tile<bool, { [BLOCK] }> = ge_tile(tbler, zero_f);
            let le_one: Tile<bool, { [BLOCK] }> = ge_tile(one_f, tbler);
            let cand: Tile<i32, { [BLOCK] }> = select(le_one, m_tile, lowest_mcs);
            let cand: Tile<i32, { [BLOCK] }> = select(ge_zero, cand, lowest_mcs);
            lowest_mcs = select(is_unset, cand, lowest_mcs);
        }

        let no_best: Tile<bool, { [BLOCK] }> = eq_tile(best_mcs, neg_one);
        let chosen: Tile<i32, { [BLOCK] }> = select(no_best, lowest_mcs, best_mcs);
        let is_sched: Tile<bool, { [BLOCK] }> = lt_tile(zero_i, re);
        let final_mcs: Tile<i32, { [BLOCK] }> = select(is_sched, chosen, fill_v);
        let final_low: Tile<i32, { [BLOCK] }> = select(is_sched, lowest_mcs, neg_one);

        unsafe { store_1d_i32::<BLOCK>(out_mcs, b0, final_mcs) };
        unsafe { store_1d_i32::<BLOCK>(out_lowest_mcs, b0, final_low) };
    }
}

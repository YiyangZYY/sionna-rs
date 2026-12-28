//! Proportional-fair (PF) single-user MIMO scheduler as one fused cutile-rs kernel.
//!
//! Matches `../pf.rs` (`pf_schedule_sumimo_sample`); Sionna's version is
//! `PFSchedulerSUMIMO` in `sionna/sys/scheduling.py`.
//!
//! Each kernel block processes `BLOCK` independent batch elements in parallel:
//! 1. Updates `rate_achieved_past_out[b, u] = beta * past_in + (1 - beta) * last`;
//! 2. For each resource element `re`, computes `pf_metric[b, re, u]` using
//!    `max(rate_achieved_past_out[b, u], 1e-12)` as denominator, finds
//!    `argmax_u` (first index on ties), and writes the one-hot mask broadcast
//!    across `num_streams` to `is_scheduled`.

#[cutile::module]
pub mod pf_kernel {
    use cutile::core::*;

    unsafe fn load_row_const<const BLOCK: i32>(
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
                ordering::Relaxed,
                Some(scope::TileBlock),
                None,
                None,
                None,
                Latency::<0>,
            )
        };
        loaded.0
    }

    unsafe fn store_row_mut<const BLOCK: i32>(
        base: *mut f32,
        stride: i32,
        elem: i32,
        b0: i32,
        val: Tile<f32, { [BLOCK] }>,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b_idx: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = b_idx * stride.broadcast(shape) + elem.broadcast(shape);
        let p: PointerTile<*mut f32, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*mut f32, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*mut f32, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*mut f32, { [BLOCK] }> = ptrs.offset_tile(offs);
        unsafe {
            store_ptr_tko(
                ptrs,
                val,
                ordering::Relaxed,
                Some(scope::TileBlock),
                None,
                None,
                Latency::<0>,
            )
        };
    }

    unsafe fn store_row_u8<const BLOCK: i32>(
        base: *mut u8,
        stride: i32,
        elem: i32,
        b0: i32,
        val: Tile<u8, { [BLOCK] }>,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b_idx: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = b_idx * stride.broadcast(shape) + elem.broadcast(shape);
        let p: PointerTile<*mut u8, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*mut u8, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*mut u8, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*mut u8, { [BLOCK] }> = ptrs.offset_tile(offs);
        unsafe {
            store_ptr_tko(
                ptrs,
                val,
                ordering::Relaxed,
                Some(scope::TileBlock),
                None,
                None,
                Latency::<0>,
            )
        };
    }

    #[cutile::entry()]
    pub unsafe fn schedule<const BLOCK: i32>(
        is_scheduled: *mut u8,
        rate_achieved_past_out: *mut f32,
        pf_metric: *mut f32,
        rate_last_slot: *const f32,
        rate_achievable_curr_slot: *const f32,
        rate_achieved_past_in: *const f32,
        encoded_num_re: i32,
        encoded_num_ut: i32,
        encoded_num_streams: i32,
        beta: f32,
    ) {
        // Odd launch scalars keep the same cache key for every input size.
        let num_re: i32 = encoded_num_re / 2i32;
        let num_ut: i32 = encoded_num_ut / 2i32;
        let num_streams: i32 = encoded_num_streams / 2i32;
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let b0: i32 = block_id.0 * BLOCK;
        let re: i32 = block_id.1;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let beta_t: Tile<f32, { [BLOCK] }> = beta.broadcast(shape);
        let one_minus_beta_t: Tile<f32, { [BLOCK] }> = (1.0f32 - beta).broadcast(shape);
        let eps: Tile<f32, { [BLOCK] }> = constant(1.0e-12f32, shape);
        let zero_i: Tile<i32, { [BLOCK] }> = constant(0i32, shape);
        let zero_u8: Tile<u8, { [BLOCK] }> = constant(0u8, shape);
        let one_u8: Tile<u8, { [BLOCK] }> = constant(1u8, shape);

        // 1. Only block y=0 writes the updated discounted average achieved rate.
        if re == 0i32 {
            for u in 0i32..num_ut {
                let past_in: Tile<f32, { [BLOCK] }> =
                    unsafe { load_row_const::<BLOCK>(rate_achieved_past_in, num_ut, u, b0) };
                let last: Tile<f32, { [BLOCK] }> =
                    unsafe { load_row_const::<BLOCK>(rate_last_slot, num_ut, u, b0) };
                let past_new: Tile<f32, { [BLOCK] }> = beta_t * past_in + one_minus_beta_t * last;
                unsafe {
                    store_row_mut::<BLOCK>(rate_achieved_past_out, num_ut, u, b0, past_new);
                };
            }
        }

        // 2. Compute PF metric and argmax for this block's resource element `re`.
        if re < num_re {
            let re_ut_stride: i32 = num_re * num_ut;
            let sched_stride: i32 = re_ut_stride * num_streams;
            let re_off: i32 = re * num_ut;
            let mut best_val: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
            let mut best_u: Tile<i32, { [BLOCK] }> = zero_i;

            for u in 0i32..num_ut {
                let past_in: Tile<f32, { [BLOCK] }> =
                    unsafe { load_row_const::<BLOCK>(rate_achieved_past_in, num_ut, u, b0) };
                let last: Tile<f32, { [BLOCK] }> =
                    unsafe { load_row_const::<BLOCK>(rate_last_slot, num_ut, u, b0) };
                let past_new: Tile<f32, { [BLOCK] }> = beta_t * past_in + one_minus_beta_t * last;
                let denom: Tile<f32, { [BLOCK] }> = max_tile(past_new, eps);
                let curr: Tile<f32, { [BLOCK] }> = unsafe {
                    load_row_const::<BLOCK>(rate_achievable_curr_slot, re_ut_stride, re_off + u, b0)
                };
                let metric: Tile<f32, { [BLOCK] }> = curr / denom;
                unsafe {
                    store_row_mut::<BLOCK>(pf_metric, re_ut_stride, re_off + u, b0, metric);
                };

                let u_tile: Tile<i32, { [BLOCK] }> = u.broadcast(shape);
                let next_best_val: Tile<f32, { [BLOCK] }> = if u == 0i32 {
                    metric
                } else {
                    select(gt_tile(metric, best_val), metric, best_val)
                };
                let next_best_u: Tile<i32, { [BLOCK] }> = if u == 0i32 {
                    zero_i
                } else {
                    select(gt_tile(metric, best_val), u_tile, best_u)
                };
                best_val = next_best_val;
                best_u = next_best_u;
            }

            // 3. Broadcast one-hot scheduling mask across streams.
            for u in 0i32..num_ut {
                let is_win: Tile<bool, { [BLOCK] }> = eq_tile(best_u, u.broadcast(shape));
                let mask_u8: Tile<u8, { [BLOCK] }> = select(is_win, one_u8, zero_u8);
                let u_stream_base: i32 = (re_off + u) * num_streams;
                for s in 0i32..num_streams {
                    unsafe {
                        store_row_u8::<BLOCK>(
                            is_scheduled,
                            sched_stride,
                            u_stream_base + s,
                            b0,
                            mask_u8,
                        );
                    };
                }
            }
        }
    }
}

//! Maximum-likelihood (ML) MIMO detector as one fused cutile-rs kernel.
//!
//! Matches `../ml.rs` (`ml_logits`). Each kernel block processes `BLOCK`
//! independent MIMO problems in parallel, iterating over all `P^S` candidate
//! symbol vectors in O(S * P) workspace per problem.

#[cutile::module]
pub mod ml_kernel {
    use cutile::core::*;

    unsafe fn load_row<const BLOCK: i32>(
        base: *mut f32,
        stride: i32,
        elem: i32,
        b0: i32,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b_idx: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = b_idx * stride.broadcast(shape) + elem.broadcast(shape);
        let p: PointerTile<*mut f32, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*mut f32, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*mut f32, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*mut f32, { [BLOCK] }> = ptrs.offset_tile(offs);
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

    unsafe fn store_row<const BLOCK: i32>(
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

    unsafe fn load_scalar_broadcast<const BLOCK: i32>(
        base: *mut f32,
        idx: i32,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> = idx.broadcast(shape);
        let p: PointerTile<*mut f32, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*mut f32, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*mut f32, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*mut f32, { [BLOCK] }> = ptrs.offset_tile(offs);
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

    unsafe fn load_slot_tok<const BLOCK: i32>(
        base: *mut f32,
        slot: i32,
        rows: i32,
        b0: i32,
        tok: Token,
    ) -> (Tile<f32, { [BLOCK] }>, Token) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> = iota(shape) + (slot * rows + b0).broadcast(shape);
        let p: PointerTile<*mut f32, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*mut f32, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*mut f32, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*mut f32, { [BLOCK] }> = ptrs.offset_tile(offs);
        unsafe {
            load_ptr_tko(
                ptrs,
                ordering::Relaxed,
                Some(scope::TileBlock),
                None,
                None,
                Some(tok),
                Latency::<0>,
            )
        }
    }

    unsafe fn store_slot_tok<const BLOCK: i32>(
        base: *mut f32,
        slot: i32,
        rows: i32,
        b0: i32,
        val: Tile<f32, { [BLOCK] }>,
        tok: Token,
    ) -> Token {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> = iota(shape) + (slot * rows + b0).broadcast(shape);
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
                Some(tok),
                Latency::<0>,
            )
        }
    }

    /// Computes per-stream symbol logits `[rows, s, p]`.
    #[cutile::entry()]
    pub unsafe fn detect<const BLOCK: i32, const MAXLOG: i32, const HAS_PRIOR: i32>(
        out_logits: *mut f32,
        y: *mut f32,
        h: *mut f32,
        points: *mut f32,
        prior: *mut f32,
        work: *mut f32,
        rows: i32,
        m: i32,
        s: i32,
        p: i32,
        total_vecs: i32,
    ) {
        let b0: i32 = get_tile_block_id().0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let neg_inf: Tile<f32, { [BLOCK] }> = constant(-1.0e30f32, shape);
        let init_thresh: Tile<f32, { [BLOCK] }> = constant(-0.5e30f32, shape);
        let sp: i32 = s * p;
        let y_stride: i32 = 2i32 * m;
        let h_stride: i32 = 2i32 * m * s;

        let mut tok: Token = new_token_unordered();
        for slot in 0i32..sp {
            tok = unsafe { store_slot_tok::<BLOCK>(work, slot, rows, b0, neg_inf, tok) };
        }

        for v in 0i32..total_vecs {
            let mut dist_sq: Tile<f32, { [BLOCK] }> = zero;
            for row in 0i32..m {
                let mut sum_re: Tile<f32, { [BLOCK] }> = zero;
                let mut sum_im: Tile<f32, { [BLOCK] }> = zero;
                let mut rem: i32 = v;
                let row_off: i32 = 2i32 * row * s;
                for rev_col in 0i32..s {
                    let col: i32 = s - 1i32 - rev_col;
                    let sym_i: i32 = rem % p;
                    rem = rem / p;
                    let h_re: Tile<f32, { [BLOCK] }> =
                        unsafe { load_row::<BLOCK>(h, h_stride, row_off + 2i32 * col, b0) };
                    let h_im: Tile<f32, { [BLOCK] }> =
                        unsafe { load_row::<BLOCK>(h, h_stride, row_off + 2i32 * col + 1i32, b0) };
                    let x_re: Tile<f32, { [BLOCK] }> =
                        unsafe { load_scalar_broadcast::<BLOCK>(points, 2i32 * sym_i) };
                    let x_im: Tile<f32, { [BLOCK] }> =
                        unsafe { load_scalar_broadcast::<BLOCK>(points, 2i32 * sym_i + 1i32) };
                    sum_re = sum_re + (h_re * x_re - h_im * x_im);
                    sum_im = sum_im + (h_re * x_im + h_im * x_re);
                }
                let y_re: Tile<f32, { [BLOCK] }> =
                    unsafe { load_row::<BLOCK>(y, y_stride, 2i32 * row, b0) };
                let y_im: Tile<f32, { [BLOCK] }> =
                    unsafe { load_row::<BLOCK>(y, y_stride, 2i32 * row + 1i32, b0) };
                let d_re: Tile<f32, { [BLOCK] }> = y_re - sum_re;
                let d_im: Tile<f32, { [BLOCK] }> = y_im - sum_im;
                dist_sq = dist_sq + d_re * d_re + d_im * d_im;
            }

            let mut exp_val: Tile<f32, { [BLOCK] }> = zero - dist_sq;
            if HAS_PRIOR == 1i32 {
                let mut rem: i32 = v;
                for rev_col in 0i32..s {
                    let col: i32 = s - 1i32 - rev_col;
                    let sym_i: i32 = rem % p;
                    rem = rem / p;
                    let pr: Tile<f32, { [BLOCK] }> =
                        unsafe { load_row::<BLOCK>(prior, sp, col * p + sym_i, b0) };
                    exp_val = exp_val + pr;
                }
            }

            let mut rem: i32 = v;
            for rev_col in 0i32..s {
                let col: i32 = s - 1i32 - rev_col;
                let sym_i: i32 = rem % p;
                rem = rem / p;
                let slot: i32 = col * p + sym_i;
                let ld: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work, slot, rows, b0, tok) };
                let cur: Tile<f32, { [BLOCK] }> = ld.0;
                tok = ld.1;
                let updated: Tile<f32, { [BLOCK] }> = if MAXLOG == 1i32 {
                    max_tile(cur, exp_val)
                } else {
                    let hi: Tile<f32, { [BLOCK] }> = max_tile(cur, exp_val);
                    let lo: Tile<f32, { [BLOCK] }> = min_tile(cur, exp_val);
                    let is_init: Tile<bool, { [BLOCK] }> = le_tile(cur, init_thresh);
                    let lse: Tile<f32, { [BLOCK] }> = hi + log(one + exp(lo - hi));
                    select(is_init, exp_val, lse)
                };
                tok = unsafe { store_slot_tok::<BLOCK>(work, slot, rows, b0, updated, tok) };
            }
        }

        for slot in 0i32..sp {
            let ld: (Tile<f32, { [BLOCK] }>, Token) =
                unsafe { load_slot_tok::<BLOCK>(work, slot, rows, b0, tok) };
            tok = ld.1;
            unsafe { store_row::<BLOCK>(out_logits, sp, slot, b0, ld.0) };
        }
    }
}

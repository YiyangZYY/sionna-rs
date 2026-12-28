//! K-Best MIMO tree-search detector as one fused cutile-rs kernel.
//!
//! Matches `../kbest.rs` (`kbest_search`). Each kernel block processes `BLOCK`
//! independent MIMO problems in parallel across all `S` layers without
//! returning to the host between layers.

#[cutile::module]
pub mod kbest_kernel {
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

    unsafe fn store_row_f32<const BLOCK: i32>(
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

    unsafe fn store_row_i32<const BLOCK: i32>(
        base: *mut i32,
        stride: i32,
        elem: i32,
        b0: i32,
        val: Tile<i32, { [BLOCK] }>,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b_idx: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = b_idx * stride.broadcast(shape) + elem.broadcast(shape);
        let p: PointerTile<*mut i32, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*mut i32, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*mut i32, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*mut i32, { [BLOCK] }> = ptrs.offset_tile(offs);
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

    unsafe fn load_f32_indexed<const BLOCK: i32>(
        base: *mut f32,
        idx: Tile<i32, { [BLOCK] }>,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let p: PointerTile<*mut f32, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*mut f32, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*mut f32, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*mut f32, { [BLOCK] }> = ptrs.offset_tile(idx);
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

    unsafe fn load_slot_f32_tok<const BLOCK: i32>(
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

    unsafe fn store_slot_f32_tok<const BLOCK: i32>(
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

    unsafe fn load_slot_i32_tok<const BLOCK: i32>(
        base: *mut i32,
        slot: i32,
        rows: i32,
        b0: i32,
        tok: Token,
    ) -> (Tile<i32, { [BLOCK] }>, Token) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> = iota(shape) + (slot * rows + b0).broadcast(shape);
        let p: PointerTile<*mut i32, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*mut i32, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*mut i32, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*mut i32, { [BLOCK] }> = ptrs.offset_tile(offs);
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

    unsafe fn load_slot_i32_dyn_tok<const BLOCK: i32>(
        base: *mut i32,
        slot: Tile<i32, { [BLOCK] }>,
        rows: i32,
        b0: i32,
        tok: Token,
    ) -> (Tile<i32, { [BLOCK] }>, Token) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> =
            iota(shape) + slot * rows.broadcast(shape) + b0.broadcast(shape);
        let p: PointerTile<*mut i32, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*mut i32, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*mut i32, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*mut i32, { [BLOCK] }> = ptrs.offset_tile(offs);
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

    unsafe fn store_slot_i32_tok<const BLOCK: i32>(
        base: *mut i32,
        slot: i32,
        rows: i32,
        b0: i32,
        val: Tile<i32, { [BLOCK] }>,
        tok: Token,
    ) -> Token {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> = iota(shape) + (slot * rows + b0).broadcast(shape);
        let p: PointerTile<*mut i32, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*mut i32, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*mut i32, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*mut i32, { [BLOCK] }> = ptrs.offset_tile(offs);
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

    #[cutile::entry()]
    pub unsafe fn search<const BLOCK: i32, const IS_COMPLEX: i32>(
        out_dists: *mut f32,
        out_inds: *mut i32,
        y: *mut f32,
        r: *mut f32,
        points: *mut f32,
        work_f: *mut f32,
        work_i: *mut i32,
        rows: i32,
        encoded_s: i32,
        encoded_k: i32,
        encoded_p: i32,
    ) {
        let s: i32 = encoded_s / 2i32;
        let k: i32 = encoded_k / 2i32;
        let p: i32 = encoded_p / 2i32;
        let b0: i32 = get_tile_block_id().0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let inf: Tile<f32, { [BLOCK] }> = constant(1.0e30f32, shape);
        let neg_inf: Tile<f32, { [BLOCK] }> = constant(-1.0e30f32, shape);
        let zero_i: Tile<i32, { [BLOCK] }> = constant(0i32, shape);
        let neg_one_i: Tile<i32, { [BLOCK] }> = constant(-1i32, shape);
        let two_i: Tile<i32, { [BLOCK] }> = constant(2i32, shape);
        let one_i: Tile<i32, { [BLOCK] }> = constant(1i32, shape);

        let elem: i32 = if IS_COMPLEX == 1i32 { 2i32 } else { 1i32 };
        let y_stride: i32 = s * elem;
        let r_stride: i32 = s * s * elem;
        let cand_off: i32 = 2i32 * k;
        let inds_stride_buf: i32 = k * s;

        let mut tok: Token = new_token_unordered();
        tok = unsafe { store_slot_f32_tok::<BLOCK>(work_f, 0i32, rows, b0, zero, tok) };

        let mut num_paths: i32 = 1i32;
        let mut cur_buf: i32 = 0i32;

        for stream in 0i32..s {
            let stream_ind: i32 = s - 1i32 - stream;
            let num_cand: i32 = num_paths * p;
            let num_paths_next: i32 = if num_cand < k { num_cand } else { k };
            let next_buf: i32 = 1i32 - cur_buf;
            let cur_d_off: i32 = cur_buf * k;
            let next_d_off: i32 = next_buf * k;
            let cur_i_off: i32 = cur_buf * inds_stride_buf;
            let next_i_off: i32 = next_buf * inds_stride_buf;

            let ys_re: Tile<f32, { [BLOCK] }> =
                unsafe { load_row::<BLOCK>(y, y_stride, stream_ind * elem, b0) };
            let ys_im: Tile<f32, { [BLOCK] }> = if IS_COMPLEX == 1i32 {
                unsafe { load_row::<BLOCK>(y, y_stride, stream_ind * elem + 1i32, b0) }
            } else {
                zero
            };

            let diag_idx: i32 = (stream_ind * s + stream_ind) * elem;
            let rd_re: Tile<f32, { [BLOCK] }> =
                unsafe { load_row::<BLOCK>(r, r_stride, diag_idx, b0) };
            let rd_im: Tile<f32, { [BLOCK] }> = if IS_COMPLEX == 1i32 {
                unsafe { load_row::<BLOCK>(r, r_stride, diag_idx + 1i32, b0) }
            } else {
                zero
            };

            for path in 0i32..num_paths {
                let mut part_re: Tile<f32, { [BLOCK] }> = zero;
                let mut part_im: Tile<f32, { [BLOCK] }> = zero;

                for prev in 0i32..stream {
                    let col: i32 = s - 1i32 - prev;
                    let r_idx: i32 = (stream_ind * s + col) * elem;
                    let ld_i: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
                        load_slot_i32_tok::<BLOCK>(
                            work_i,
                            cur_i_off + path * s + prev,
                            rows,
                            b0,
                            tok,
                        )
                    };
                    let sym_idx: Tile<i32, { [BLOCK] }> = ld_i.0;
                    tok = ld_i.1;
                    if IS_COMPLEX == 1i32 {
                        let r_re: Tile<f32, { [BLOCK] }> =
                            unsafe { load_row::<BLOCK>(r, r_stride, r_idx, b0) };
                        let r_im: Tile<f32, { [BLOCK] }> =
                            unsafe { load_row::<BLOCK>(r, r_stride, r_idx + 1i32, b0) };
                        let s_re: Tile<f32, { [BLOCK] }> =
                            unsafe { load_f32_indexed::<BLOCK>(points, sym_idx * two_i) };
                        let s_im: Tile<f32, { [BLOCK] }> =
                            unsafe { load_f32_indexed::<BLOCK>(points, sym_idx * two_i + one_i) };
                        part_re = part_re + (r_re * s_re - r_im * s_im);
                        part_im = part_im + (r_re * s_im + r_im * s_re);
                    } else {
                        let r_re: Tile<f32, { [BLOCK] }> =
                            unsafe { load_row::<BLOCK>(r, r_stride, r_idx, b0) };
                        let s_re: Tile<f32, { [BLOCK] }> =
                            unsafe { load_f32_indexed::<BLOCK>(points, sym_idx) };
                        part_re = part_re + r_re * s_re;
                    }
                }

                let base_re: Tile<f32, { [BLOCK] }> = ys_re - part_re;
                let base_im: Tile<f32, { [BLOCK] }> = ys_im - part_im;
                let ld_d: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_f32_tok::<BLOCK>(work_f, cur_d_off + path, rows, b0, tok) };
                let prev_d: Tile<f32, { [BLOCK] }> = ld_d.0;
                tok = ld_d.1;

                for sym_i in 0i32..p {
                    let delta: Tile<f32, { [BLOCK] }> = if IS_COMPLEX == 1i32 {
                        let s_re: Tile<f32, { [BLOCK] }> = unsafe {
                            load_f32_indexed::<BLOCK>(points, (2i32 * sym_i).broadcast(shape))
                        };
                        let s_im: Tile<f32, { [BLOCK] }> = unsafe {
                            load_f32_indexed::<BLOCK>(
                                points,
                                (2i32 * sym_i + 1i32).broadcast(shape),
                            )
                        };
                        let d_re: Tile<f32, { [BLOCK] }> = base_re - (rd_re * s_re - rd_im * s_im);
                        let d_im: Tile<f32, { [BLOCK] }> = base_im - (rd_re * s_im + rd_im * s_re);
                        d_re * d_re + d_im * d_im
                    } else {
                        let s_re: Tile<f32, { [BLOCK] }> =
                            unsafe { load_f32_indexed::<BLOCK>(points, sym_i.broadcast(shape)) };
                        let d_re: Tile<f32, { [BLOCK] }> = base_re - rd_re * s_re;
                        d_re * d_re
                    };
                    tok = unsafe {
                        store_slot_f32_tok::<BLOCK>(
                            work_f,
                            cand_off + path * p + sym_i,
                            rows,
                            b0,
                            prev_d + delta,
                            tok,
                        )
                    };
                }
            }

            let p_tile: Tile<i32, { [BLOCK] }> = p.broadcast(shape);
            let s_tile: Tile<i32, { [BLOCK] }> = s.broadcast(shape);
            let cur_i_off_tile: Tile<i32, { [BLOCK] }> = cur_i_off.broadcast(shape);

            // Walk the candidates in ascending `(distance, index)` order, one step
            // per output path. Taking the successor of the last winner leaves the
            // candidate distances untouched, so the scratch array is only ever read.
            let mut prev_d: Tile<f32, { [BLOCK] }> = neg_inf;
            let mut prev_c: Tile<i32, { [BLOCK] }> = neg_one_i;

            for out_p in 0i32..num_paths_next {
                let mut best_d: Tile<f32, { [BLOCK] }> = inf;
                let mut best_c: Tile<i32, { [BLOCK] }> = zero_i;
                for c in 0i32..num_cand {
                    let ld_c: (Tile<f32, { [BLOCK] }>, Token) =
                        unsafe { load_slot_f32_tok::<BLOCK>(work_f, cand_off + c, rows, b0, tok) };
                    let cd: Tile<f32, { [BLOCK] }> = ld_c.0;
                    tok = ld_c.1;
                    let c_tile: Tile<i32, { [BLOCK] }> = c.broadcast(shape);
                    // Not yet taken: `(cd, c)` is after `(prev_d, prev_c)`.
                    let after: Tile<bool, { [BLOCK] }> =
                        gt_tile(cd, prev_d) | (eq_tile(cd, prev_d) & gt_tile(c_tile, prev_c));
                    // Ties keep the first `c`, since `c` ascends and the test is strict.
                    let better: Tile<bool, { [BLOCK] }> = after & lt_tile(cd, best_d);
                    best_d = select(better, cd, best_d);
                    best_c = select(better, c_tile, best_c);
                }
                prev_d = best_d;
                prev_c = best_c;

                tok = unsafe {
                    store_slot_f32_tok::<BLOCK>(work_f, next_d_off + out_p, rows, b0, best_d, tok)
                };

                let old_path: Tile<i32, { [BLOCK] }> = best_c / p_tile;
                let sym_i: Tile<i32, { [BLOCK] }> = best_c - old_path * p_tile;

                for prev in 0i32..stream {
                    let src_slot: Tile<i32, { [BLOCK] }> =
                        cur_i_off_tile + old_path * s_tile + prev.broadcast(shape);
                    let ld_ind: (Tile<i32, { [BLOCK] }>, Token) =
                        unsafe { load_slot_i32_dyn_tok::<BLOCK>(work_i, src_slot, rows, b0, tok) };
                    tok = ld_ind.1;
                    tok = unsafe {
                        store_slot_i32_tok::<BLOCK>(
                            work_i,
                            next_i_off + out_p * s + prev,
                            rows,
                            b0,
                            ld_ind.0,
                            tok,
                        )
                    };
                }
                tok = unsafe {
                    store_slot_i32_tok::<BLOCK>(
                        work_i,
                        next_i_off + out_p * s + stream,
                        rows,
                        b0,
                        sym_i,
                        tok,
                    )
                };
            }

            cur_buf = next_buf;
            num_paths = num_paths_next;
        }

        let final_d_off: i32 = cur_buf * k;
        let final_i_off: i32 = cur_buf * inds_stride_buf;
        for path in 0i32..k {
            let ld_d: (Tile<f32, { [BLOCK] }>, Token) =
                unsafe { load_slot_f32_tok::<BLOCK>(work_f, final_d_off + path, rows, b0, tok) };
            tok = ld_d.1;
            unsafe { store_row_f32::<BLOCK>(out_dists, k, path, b0, ld_d.0) };
            for stream in 0i32..s {
                let ld_i: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
                    load_slot_i32_tok::<BLOCK>(
                        work_i,
                        final_i_off + path * s + (s - 1i32 - stream),
                        rows,
                        b0,
                        tok,
                    )
                };
                tok = ld_i.1;
                unsafe { store_row_i32::<BLOCK>(out_inds, k * s, path * s + stream, b0, ld_i.0) };
            }
        }
    }
}

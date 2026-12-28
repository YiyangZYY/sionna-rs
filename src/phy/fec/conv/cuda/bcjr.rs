//! BCJR decoding of a rate-1/n convolutional code as one fused cutile-rs
//! kernel.
//!
//! The maths and its readable version are in `../bcjr.rs`, which this kernel
//! is tested against; Sionna's version is `BCJRDecoder` in
//! `sionna/phy/fec/conv/decoding.py`.
//!
//! Each kernel block decodes `BLOCK` codewords in parallel (`ALG`: 0 = Map,
//! 1 = Log, 2 = MaxLog). Work buffers are codeword-major (`[slot, rows]`):
//! - `alpha`: `(num_syms + 1) * ns * rows` floats;
//! - `work_f`: `(2 * ns + (1 << conv_n)) * rows` floats: ping-pong `beta`
//!   buffers (`0..2*ns`) and per-step log symbol metrics (`2*ns..`).

#[cutile::module]
pub mod bcjr_kernel {
    use cutile::core::*;

    unsafe fn load_scalar_i32(base: *const i32, idx: i32) -> i32 {
        let p: PointerTile<*const i32, { [] }> = pointer_to_tile(base);
        let o: Tile<i32, { [] }> = scalar_to_tile(idx);
        let p: PointerTile<*const i32, { [] }> = p.offset_tile(o);
        let loaded: (Tile<i32, { [] }>, Token) = unsafe {
            load_ptr_tko(
                p,
                ordering::Weak,
                None::<scope::TileBlock>,
                None,
                None,
                None,
                Latency::<0>,
            )
        };
        tile_to_scalar(loaded.0)
    }

    unsafe fn load_col<const BLOCK: i32>(
        base: *const f32,
        col: i32,
        stride: i32,
        b0: i32,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = b * stride.broadcast(shape) + col.broadcast(shape);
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

    unsafe fn store_col<const BLOCK: i32>(
        base: *mut f32,
        col: i32,
        stride: i32,
        b0: i32,
        val: Tile<f32, { [BLOCK] }>,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = b * stride.broadcast(shape) + col.broadcast(shape);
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

    /// Semiring sum of two tiles (`ALG`: 0 = Map, 1 = Log, 2 = MaxLog).
    fn combine2<const BLOCK: i32, const ALG: i32>(
        a: Tile<f32, { [BLOCK] }>,
        b: Tile<f32, { [BLOCK] }>,
    ) -> Tile<f32, { [BLOCK] }> {
        if ALG == 0i32 {
            a + b
        } else if ALG == 2i32 {
            max_tile(a, b)
        } else {
            let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
            let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
            let neg_inf: Tile<f32, { [BLOCK] }> = constant(f32::NEG_INFINITY, shape);
            let hi: Tile<f32, { [BLOCK] }> = max_tile(a, b);
            let lo: Tile<f32, { [BLOCK] }> = min_tile(a, b);
            let both_neg_inf: Tile<bool, { [BLOCK] }> = eq_tile(hi, neg_inf);
            let diff: Tile<f32, { [BLOCK] }> = select(both_neg_inf, neg_inf, lo - hi);
            select(both_neg_inf, neg_inf, hi + log(one + exp(diff)))
        }
    }

    /// Semiring product of two tiles.
    fn times<const BLOCK: i32, const ALG: i32>(
        a: Tile<f32, { [BLOCK] }>,
        b: Tile<f32, { [BLOCK] }>,
    ) -> Tile<f32, { [BLOCK] }> {
        if ALG == 0i32 { a * b } else { a + b }
    }

    /// Writes `-0.5 * sum_j (1 - 2 b_j) y_j` for every output symbol at step `t`
    /// into `work_f[sym_base .. sym_base + 2^conv_n]`.
    unsafe fn compute_sym_metrics<const BLOCK: i32>(
        y: *const f32,
        work_f: *mut f32,
        t: i32,
        conv_n: i32,
        y_stride: i32,
        sym_base: i32,
        rows: i32,
        b0: i32,
        mut tok: Token,
    ) -> Token {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let f0: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let pos_half: Tile<f32, { [BLOCK] }> = constant(0.5f32, shape);
        let neg_half: Tile<f32, { [BLOCK] }> = constant(-0.5f32, shape);
        let num_out: i32 = 1i32 << conv_n;

        for sym in 0i32..num_out {
            let mut acc: Tile<f32, { [BLOCK] }> = f0;
            for j in 0i32..conv_n {
                let yj: Tile<f32, { [BLOCK] }> =
                    unsafe { load_col::<BLOCK>(y, t * conv_n + j, y_stride, b0) };
                let bit: i32 = (sym >> (conv_n - 1i32 - j)) & 1i32;
                // -0.5 * (1 - 2*bit) = +0.5 if bit == 1 else -0.5
                let coeff: Tile<f32, { [BLOCK] }> = if bit == 1i32 { pos_half } else { neg_half };
                acc = acc + coeff * yj;
            }
            tok = unsafe { store_slot_tok::<BLOCK>(work_f, sym_base + sym, rows, b0, acc, tok) };
        }
        tok
    }

    /// BCJR-decodes `BLOCK` codewords (`ALG`: 0 = Map, 1 = Log, 2 = MaxLog).
    #[cutile::entry()]
    pub unsafe fn decode<const BLOCK: i32, const ALG: i32>(
        llr: *mut f32,
        y: *const f32,
        llr_a: *const f32,
        to_nodes: *const i32,
        from_nodes: *const i32,
        op_by_fromnode: *const i32,
        op_by_tonode: *const i32,
        ip_by_tonode: *const i32,
        alpha: *mut f32,
        work_f: *mut f32,
        rows: i32,
        encoded_ns: i32,
        encoded_conv_n: i32,
        encoded_num_syms: i32,
        encoded_terminate: i32,
        uniform_init: f32,
    ) {
        let ns: i32 = encoded_ns / 2i32;
        let conv_n: i32 = encoded_conv_n / 2i32;
        let num_syms: i32 = encoded_num_syms / 2i32;
        let terminate: i32 = encoded_terminate / 2i32;
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let b0: i32 = block_id.0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let f0: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let f1: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let half: Tile<f32, { [BLOCK] }> = constant(0.5f32, shape);
        let neg_inf: Tile<f32, { [BLOCK] }> = constant(f32::NEG_INFINITY, shape);
        let zero: Tile<f32, { [BLOCK] }> = if ALG == 0i32 { f0 } else { neg_inf };
        let one: Tile<f32, { [BLOCK] }> = if ALG == 0i32 { f1 } else { f0 };

        let y_stride: i32 = num_syms * conv_n;
        let sym_base: i32 = 2i32 * ns;
        let mut tok: Token = new_token_unordered();

        // Forward pass: alpha_0 = [one, zero, ..., zero].
        tok = unsafe { store_slot_tok::<BLOCK>(alpha, 0i32, rows, b0, one, tok) };
        for s in 1i32..ns {
            tok = unsafe { store_slot_tok::<BLOCK>(alpha, s, rows, b0, zero, tok) };
        }

        for t in 0i32..num_syms {
            tok = unsafe {
                compute_sym_metrics::<BLOCK>(
                    y, work_f, t, conv_n, y_stride, sym_base, rows, b0, tok,
                )
            };
            let half_la: Tile<f32, { [BLOCK] }> =
                half * unsafe { load_col::<BLOCK>(llr_a, t, num_syms, b0) };

            let mut norm_sum: Tile<f32, { [BLOCK] }> = f0;
            for s in 0i32..ns {
                let from0: i32 = unsafe { load_scalar_i32(from_nodes, 2i32 * s) };
                let from1: i32 = unsafe { load_scalar_i32(from_nodes, 2i32 * s + 1i32) };
                let op0: i32 = unsafe { load_scalar_i32(op_by_tonode, 2i32 * s) };
                let op1: i32 = unsafe { load_scalar_i32(op_by_tonode, 2i32 * s + 1i32) };
                let ip0: i32 = unsafe { load_scalar_i32(ip_by_tonode, 2i32 * s) };
                let ip1: i32 = unsafe { load_scalar_i32(ip_by_tonode, 2i32 * s + 1i32) };

                let sm0: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work_f, sym_base + op0, rows, b0, tok) };
                let sm1: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work_f, sym_base + op1, rows, b0, sm0.1) };
                let a0: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(alpha, t * ns + from0, rows, b0, sm1.1) };
                let a1: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(alpha, t * ns + from1, rows, b0, a0.1) };
                tok = a1.1;

                let g0_log: Tile<f32, { [BLOCK] }> = if ip0 == 1i32 {
                    sm0.0 + half_la
                } else {
                    sm0.0 - half_la
                };
                let g1_log: Tile<f32, { [BLOCK] }> = if ip1 == 1i32 {
                    sm1.0 + half_la
                } else {
                    sm1.0 - half_la
                };
                let g0: Tile<f32, { [BLOCK] }> = if ALG == 0i32 { exp(g0_log) } else { g0_log };
                let g1: Tile<f32, { [BLOCK] }> = if ALG == 0i32 { exp(g1_log) } else { g1_log };

                let val: Tile<f32, { [BLOCK] }> = combine2::<BLOCK, ALG>(
                    times::<BLOCK, ALG>(a0.0, g0),
                    times::<BLOCK, ALG>(a1.0, g1),
                );
                tok = unsafe {
                    store_slot_tok::<BLOCK>(alpha, (t + 1i32) * ns + s, rows, b0, val, tok)
                };
                if ALG == 0i32 {
                    norm_sum = norm_sum + val;
                }
            }
            if ALG == 0i32 {
                for s in 0i32..ns {
                    let v: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                        load_slot_tok::<BLOCK>(alpha, (t + 1i32) * ns + s, rows, b0, tok)
                    };
                    tok = unsafe {
                        store_slot_tok::<BLOCK>(
                            alpha,
                            (t + 1i32) * ns + s,
                            rows,
                            b0,
                            v.0 / norm_sum,
                            v.1,
                        )
                    };
                }
            }
        }

        // Backward pass: initialise beta at slot 0..ns.
        if terminate != 0i32 {
            tok = unsafe { store_slot_tok::<BLOCK>(work_f, 0i32, rows, b0, one, tok) };
            for s in 1i32..ns {
                tok = unsafe { store_slot_tok::<BLOCK>(work_f, s, rows, b0, zero, tok) };
            }
        } else {
            let uniform: Tile<f32, { [BLOCK] }> = uniform_init.broadcast(shape);
            for s in 0i32..ns {
                tok = unsafe { store_slot_tok::<BLOCK>(work_f, s, rows, b0, uniform, tok) };
            }
        }

        for t_rev in 0i32..num_syms {
            let t: i32 = num_syms - 1i32 - t_rev;
            let cur_base: i32 = (t_rev % 2i32) * ns;
            let nxt_base: i32 = ((t_rev + 1i32) % 2i32) * ns;

            tok = unsafe {
                compute_sym_metrics::<BLOCK>(
                    y, work_f, t, conv_n, y_stride, sym_base, rows, b0, tok,
                )
            };
            let half_la: Tile<f32, { [BLOCK] }> =
                half * unsafe { load_col::<BLOCK>(llr_a, t, num_syms, b0) };

            let mut p0: Tile<f32, { [BLOCK] }> = zero;
            let mut p1: Tile<f32, { [BLOCK] }> = zero;
            let mut norm_sum: Tile<f32, { [BLOCK] }> = f0;

            for s in 0i32..ns {
                let to0: i32 = unsafe { load_scalar_i32(to_nodes, 2i32 * s) };
                let to1: i32 = unsafe { load_scalar_i32(to_nodes, 2i32 * s + 1i32) };
                let op0: i32 = unsafe { load_scalar_i32(op_by_fromnode, 2i32 * s) };
                let op1: i32 = unsafe { load_scalar_i32(op_by_fromnode, 2i32 * s + 1i32) };

                let sm0: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work_f, sym_base + op0, rows, b0, tok) };
                let sm1: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work_f, sym_base + op1, rows, b0, sm0.1) };
                let b0_v: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work_f, cur_base + to0, rows, b0, sm1.1) };
                let b1_v: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work_f, cur_base + to1, rows, b0, b0_v.1) };
                let a_s: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(alpha, t * ns + s, rows, b0, b1_v.1) };
                tok = a_s.1;

                let g0_log: Tile<f32, { [BLOCK] }> = sm0.0 - half_la;
                let g1_log: Tile<f32, { [BLOCK] }> = sm1.0 + half_la;
                let g0: Tile<f32, { [BLOCK] }> = if ALG == 0i32 { exp(g0_log) } else { g0_log };
                let g1: Tile<f32, { [BLOCK] }> = if ALG == 0i32 { exp(g1_log) } else { g1_log };

                let th0: Tile<f32, { [BLOCK] }> = times::<BLOCK, ALG>(g0, b0_v.0);
                let th1: Tile<f32, { [BLOCK] }> = times::<BLOCK, ALG>(g1, b1_v.0);

                p0 = combine2::<BLOCK, ALG>(p0, times::<BLOCK, ALG>(a_s.0, th0));
                p1 = combine2::<BLOCK, ALG>(p1, times::<BLOCK, ALG>(a_s.0, th1));

                let nb: Tile<f32, { [BLOCK] }> = combine2::<BLOCK, ALG>(th0, th1);
                tok = unsafe { store_slot_tok::<BLOCK>(work_f, nxt_base + s, rows, b0, nb, tok) };
                if ALG == 0i32 {
                    norm_sum = norm_sum + nb;
                }
            }

            let out_llr: Tile<f32, { [BLOCK] }> = if ALG == 0i32 { log(p1 / p0) } else { p1 - p0 };
            unsafe { store_col::<BLOCK>(llr, t, num_syms, b0, out_llr) };

            if ALG == 0i32 {
                for s in 0i32..ns {
                    let v: (Tile<f32, { [BLOCK] }>, Token) =
                        unsafe { load_slot_tok::<BLOCK>(work_f, nxt_base + s, rows, b0, tok) };
                    tok = unsafe {
                        store_slot_tok::<BLOCK>(work_f, nxt_base + s, rows, b0, v.0 / norm_sum, v.1)
                    };
                }
            }
        }
    }
}

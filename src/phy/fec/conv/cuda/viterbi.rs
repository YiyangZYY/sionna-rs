//! Viterbi decoding of a rate-1/n convolutional code as one fused cutile-rs
//! kernel.
//!
//! The maths and its readable version are in `../viterbi.rs`, which this
//! kernel is tested against; Sionna's version is `ViterbiDecoder` in
//! `sionna/phy/fec/conv/decoding.py`.
//!
//! Each kernel block decodes `BLOCK` codewords in parallel. Work buffers are
//! codeword-major (`[slot, rows]`) so every `[BLOCK]` load and store is
//! coalesced:
//! - `work_f`: `(2 * ns + (1 << conv_n)) * rows` floats: ping-pong state
//!   metrics `metric[0..2*ns]` and per-step branch metrics `bm[0..2^conv_n]`;
//! - `survivor`: `num_syms * ns * rows` bytes (`0` or `1`, which arrival won).

#[cutile::module]
pub mod viterbi_kernel {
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

    unsafe fn store_u8_slot_tok<const BLOCK: i32>(
        base: *mut u8,
        slot: i32,
        rows: i32,
        b0: i32,
        val: Tile<u8, { [BLOCK] }>,
        tok: Token,
    ) -> Token {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> = iota(shape) + (slot * rows + b0).broadcast(shape);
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
                Some(tok),
                Latency::<0>,
            )
        }
    }

    unsafe fn gather_u8_slot_tok<const BLOCK: i32>(
        base: *mut u8,
        slot: Tile<i32, { [BLOCK] }>,
        rows: i32,
        b0: i32,
        tok: Token,
    ) -> (Tile<u8, { [BLOCK] }>, Token) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> =
            slot * rows.broadcast(shape) + iota(shape) + b0.broadcast(shape);
        let p: PointerTile<*mut u8, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*mut u8, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*mut u8, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*mut u8, { [BLOCK] }> = ptrs.offset_tile(offs);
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

    unsafe fn gather_i32<const BLOCK: i32>(
        base: *const i32,
        idx: Tile<i32, { [BLOCK] }>,
    ) -> Tile<i32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let p: PointerTile<*const i32, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*const i32, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*const i32, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*const i32, { [BLOCK] }> = ptrs.offset_tile(idx);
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

    /// Viterbi-decodes `BLOCK` codewords (`HARD`: 0 = soft logits, 1 = hard bits).
    #[cutile::entry()]
    pub unsafe fn decode<const BLOCK: i32, const HARD: i32>(
        u_hat: *mut f32,
        y: *const f32,
        from_nodes: *const i32,
        op_by_tonode: *const i32,
        ip_by_tonode: *const i32,
        work_f: *mut f32,
        survivor: *mut u8,
        rows: i32,
        encoded_ns: i32,
        encoded_conv_n: i32,
        encoded_num_syms: i32,
        encoded_terminate: i32,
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
        let f2: Tile<f32, { [BLOCK] }> = constant(2.0f32, shape);
        let half: Tile<f32, { [BLOCK] }> = constant(0.5f32, shape);
        let unreached: Tile<f32, { [BLOCK] }> = constant(1048576.0f32, shape);
        let u0: Tile<u8, { [BLOCK] }> = constant(0u8, shape);
        let u1: Tile<u8, { [BLOCK] }> = constant(1u8, shape);
        let i0: Tile<i32, { [BLOCK] }> = constant(0i32, shape);
        let i1: Tile<i32, { [BLOCK] }> = constant(1i32, shape);
        let i2: Tile<i32, { [BLOCK] }> = constant(2i32, shape);

        let y_stride: i32 = num_syms * conv_n;
        let num_out: i32 = 1i32 << conv_n;
        let bm_base: i32 = 2i32 * ns;
        let mut tok: Token = new_token_unordered();

        // Initialise state metrics: state 0 starts at 0, all others at 2^20.
        tok = unsafe { store_slot_tok::<BLOCK>(work_f, 0i32, rows, b0, f0, tok) };
        for s in 1i32..ns {
            tok = unsafe { store_slot_tok::<BLOCK>(work_f, s, rows, b0, unreached, tok) };
        }

        // Forward pass: branch metrics, add-compare-select, survivor storage.
        for t in 0i32..num_syms {
            for sym in 0i32..num_out {
                let mut acc: Tile<f32, { [BLOCK] }> = f0;
                for j in 0i32..conv_n {
                    let yj: Tile<f32, { [BLOCK] }> =
                        unsafe { load_col::<BLOCK>(y, t * conv_n + j, y_stride, b0) };
                    let bit: i32 = (sym >> (conv_n - 1i32 - j)) & 1i32;
                    if HARD == 1i32 {
                        let rem: Tile<f32, { [BLOCK] }> = yj - f2 * floor(yj * half);
                        let bf: Tile<f32, { [BLOCK] }> = if bit == 1i32 { f1 } else { f0 };
                        acc = acc + absf(rem - bf);
                    } else {
                        let sign: Tile<f32, { [BLOCK] }> = if bit == 1i32 { f0 - f1 } else { f1 };
                        acc = acc + sign * yj;
                    }
                }
                tok = unsafe { store_slot_tok::<BLOCK>(work_f, bm_base + sym, rows, b0, acc, tok) };
            }

            let cur_base: i32 = (t % 2i32) * ns;
            let nxt_base: i32 = ((t + 1i32) % 2i32) * ns;
            for s in 0i32..ns {
                let from0: i32 = unsafe { load_scalar_i32(from_nodes, 2i32 * s) };
                let from1: i32 = unsafe { load_scalar_i32(from_nodes, 2i32 * s + 1i32) };
                let op0: i32 = unsafe { load_scalar_i32(op_by_tonode, 2i32 * s) };
                let op1: i32 = unsafe { load_scalar_i32(op_by_tonode, 2i32 * s + 1i32) };

                let m0: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work_f, cur_base + from0, rows, b0, tok) };
                let b0_m: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work_f, bm_base + op0, rows, b0, m0.1) };
                let m1: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work_f, cur_base + from1, rows, b0, b0_m.1) };
                let b1_m: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work_f, bm_base + op1, rows, b0, m1.1) };
                tok = b1_m.1;

                let c0: Tile<f32, { [BLOCK] }> = m0.0 + b0_m.0;
                let c1: Tile<f32, { [BLOCK] }> = m1.0 + b1_m.0;
                let pick1: Tile<bool, { [BLOCK] }> = lt_tile(c1, c0);
                let best_m: Tile<f32, { [BLOCK] }> = select(pick1, c1, c0);
                let surv: Tile<u8, { [BLOCK] }> = select(pick1, u1, u0);
                tok =
                    unsafe { store_slot_tok::<BLOCK>(work_f, nxt_base + s, rows, b0, best_m, tok) };
                tok = unsafe {
                    store_u8_slot_tok::<BLOCK>(survivor, t * ns + s, rows, b0, surv, tok)
                };
            }
        }

        // End state: 0 if terminated, else argmin over states (ties to lower).
        let final_base: i32 = (num_syms % 2i32) * ns;
        let mut state: Tile<i32, { [BLOCK] }> = i0;
        if terminate == 0i32 {
            let init_v: (Tile<f32, { [BLOCK] }>, Token) =
                unsafe { load_slot_tok::<BLOCK>(work_f, final_base, rows, b0, tok) };
            let mut best_val: Tile<f32, { [BLOCK] }> = init_v.0;
            tok = init_v.1;
            for s in 1i32..ns {
                let v: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work_f, final_base + s, rows, b0, tok) };
                tok = v.1;
                let better: Tile<bool, { [BLOCK] }> = lt_tile(v.0, best_val);
                best_val = select(better, v.0, best_val);
                state = select(better, s.broadcast(shape), state);
            }
        }

        // Traceback from t = num_syms - 1 down to 0.
        for t_rev in 0i32..num_syms {
            let t: i32 = num_syms - 1i32 - t_rev;
            let slot: Tile<i32, { [BLOCK] }> = (t * ns).broadcast(shape) + state;
            let surv_ld: (Tile<u8, { [BLOCK] }>, Token) =
                unsafe { gather_u8_slot_tok::<BLOCK>(survivor, slot, rows, b0, tok) };
            tok = surv_ld.1;
            let surv_i: Tile<i32, { [BLOCK] }> = select(ne_tile(surv_ld.0, u0), i1, i0);
            let tab_idx: Tile<i32, { [BLOCK] }> = state * i2 + surv_i;
            let u: Tile<i32, { [BLOCK] }> = unsafe { gather_i32::<BLOCK>(ip_by_tonode, tab_idx) };
            let prev: Tile<i32, { [BLOCK] }> = unsafe { gather_i32::<BLOCK>(from_nodes, tab_idx) };
            let bit_f: Tile<f32, { [BLOCK] }> = select(eq_tile(u, i1), f1, f0);
            unsafe { store_col::<BLOCK>(u_hat, t, num_syms, b0, bit_f) };
            state = prev;
        }
    }
}

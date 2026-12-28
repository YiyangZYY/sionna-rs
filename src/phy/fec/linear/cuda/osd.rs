//! Ordered-statistics decoding (OSD) of binary linear block codes as one fused
//! cutile-rs kernel.
//!
//! The maths and its readable version are in `../osd.rs`, which this kernel is
//! tested against; Sionna's version is `OSDecoder` in
//! `sionna/phy/fec/linear/decoding.py`.
//!
//! Each kernel block decodes `BLOCK` codewords in parallel for orders `t <= 4`.
//! The reliability order `order` (`[rows, n]` `i32`, descending `|llr|`, stable)
//! is computed by PyTorch's radix sort before launch. Inside the kernel:
//! 1. Pack `gm` permuted by `order` into bit-packed 32-bit words (`words = ceil(n / 32)`).
//! 2. Gauss-Jordan eliminate over GF(2) using word-wide XORs.
//! 3. Score order-0 and every flip pattern of size `1..=t` in `itertools.combinations`
//!    order, keeping the candidate minimising `-sum_{j: c_j=1} llr_ord[j]`
//!    (mathematically equivalent to `mean_j log(1 + exp(llr_j (1 - 2 c_j)))`
//!    up to a candidate-independent constant, without overflow in f32).
//! 4. Scatter the winning bits back through `order` into `c_hat`.
//!
//! Work buffers (codeword-major `[slot, rows]` for coalesced `[BLOCK]` accesses):
//! - `work_i`: `(k + 3) * words * rows` `i32`:
//!   - `gm_bits` at `0`: `[k * words, rows]`
//!   - `c0_bits` at `k * words`: `[words, rows]`
//!   - `best_bits` at `(k + 1) * words`: `[words, rows]`
//!   - `cand_bits` at `(k + 2) * words`: `[words, rows]`
//! - `work_f`: `n * rows` `f32`: clamped, reliability-ordered `llr_ord`.

#[cutile::module]
pub mod osd_kernel {
    use cutile::core::*;

    unsafe fn load_col_i32<const BLOCK: i32>(
        base: *const i32,
        col: i32,
        stride: i32,
        b0: i32,
    ) -> Tile<i32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = b * stride.broadcast(shape) + col.broadcast(shape);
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

    unsafe fn gather_llr<const BLOCK: i32>(
        base: *const f32,
        col: Tile<i32, { [BLOCK] }>,
        n: i32,
        b0: i32,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = b * n.broadcast(shape) + col;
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

    unsafe fn scatter_out<const BLOCK: i32>(
        base: *mut f32,
        col: Tile<i32, { [BLOCK] }>,
        n: i32,
        b0: i32,
        val: Tile<f32, { [BLOCK] }>,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = b * n.broadcast(shape) + col;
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

    unsafe fn gather_gm_u8<const BLOCK: i32>(
        gm: *const u8,
        row_off: i32,
        col: Tile<i32, { [BLOCK] }>,
    ) -> Tile<u8, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> = row_off.broadcast(shape) + col;
        let p: PointerTile<*const u8, { [] }> = pointer_to_tile(gm);
        let p: PointerTile<*const u8, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*const u8, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*const u8, { [BLOCK] }> = ptrs.offset_tile(offs);
        let loaded: (Tile<u8, { [BLOCK] }>, Token) = unsafe {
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

    unsafe fn load_i32_tok<const BLOCK: i32>(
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

    unsafe fn store_i32_tok<const BLOCK: i32>(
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

    unsafe fn gather_i32_slot_tok<const BLOCK: i32>(
        base: *mut i32,
        slot: Tile<i32, { [BLOCK] }>,
        rows: i32,
        b0: i32,
        tok: Token,
    ) -> (Tile<i32, { [BLOCK] }>, Token) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> =
            slot * rows.broadcast(shape) + iota(shape) + b0.broadcast(shape);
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

    unsafe fn load_f32_tok<const BLOCK: i32>(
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

    unsafe fn store_f32_tok<const BLOCK: i32>(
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

    unsafe fn gather_f32_slot_tok<const BLOCK: i32>(
        base: *mut f32,
        slot: Tile<i32, { [BLOCK] }>,
        rows: i32,
        b0: i32,
        tok: Token,
    ) -> (Tile<f32, { [BLOCK] }>, Token) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> =
            slot * rows.broadcast(shape) + iota(shape) + b0.broadcast(shape);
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

    /// Scores `work_i[cand_base .. cand_base + words]` against `work_f[0..n]`
    /// and updates `d_best` and `work_i[best_base ..]` where strictly smaller.
    unsafe fn score_and_update<const BLOCK: i32>(
        work_i: *mut i32,
        work_f: *mut f32,
        cand_base: i32,
        best_base: i32,
        words: i32,
        n: i32,
        rows: i32,
        b0: i32,
        d_best: Tile<f32, { [BLOCK] }>,
        mut tok: Token,
    ) -> (Tile<f32, { [BLOCK] }>, Token) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let f0: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let i0: Tile<i32, { [BLOCK] }> = constant(0i32, shape);
        let mut d: Tile<f32, { [BLOCK] }> = f0;

        for w in 0i32..words {
            let cw: (Tile<i32, { [BLOCK] }>, Token) =
                unsafe { load_i32_tok::<BLOCK>(work_i, cand_base + w, rows, b0, tok) };
            tok = cw.1;
            let base_j: i32 = w * 32i32;
            let rem: i32 = n - base_j;
            let bits_in_w: i32 = if rem < 32i32 { rem } else { 32i32 };
            for bit in 0i32..bits_in_w {
                let mask: Tile<i32, { [BLOCK] }> = (1i32 << bit).broadcast(shape);
                let is_one: Tile<bool, { [BLOCK] }> = ne_tile(cw.0 & mask, i0);
                let lj: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_f32_tok::<BLOCK>(work_f, base_j + bit, rows, b0, tok) };
                tok = lj.1;
                // Minimising sum(-l_j for c_j = 1) is equivalent to minimising
                // mean_j log(1 + exp(l_j (1 - 2 c_j))).
                d = d - select(is_one, lj.0, f0);
            }
        }

        let better: Tile<bool, { [BLOCK] }> = lt_tile(d, d_best);
        let new_best: Tile<f32, { [BLOCK] }> = select(better, d, d_best);
        for w in 0i32..words {
            let cw: (Tile<i32, { [BLOCK] }>, Token) =
                unsafe { load_i32_tok::<BLOCK>(work_i, cand_base + w, rows, b0, tok) };
            let bw: (Tile<i32, { [BLOCK] }>, Token) =
                unsafe { load_i32_tok::<BLOCK>(work_i, best_base + w, rows, b0, cw.1) };
            let chosen: Tile<i32, { [BLOCK] }> = select(better, cw.0, bw.0);
            tok = unsafe { store_i32_tok::<BLOCK>(work_i, best_base + w, rows, b0, chosen, bw.1) };
        }
        (new_best, tok)
    }

    /// OSD-decodes `BLOCK` codewords for orders `0 <= t <= 4`.
    #[cutile::entry()]
    pub unsafe fn decode<const BLOCK: i32>(
        c_hat: *mut f32,
        llr: *const f32,
        order: *const i32,
        gm: *const u8,
        work_i: *mut i32,
        work_f: *mut f32,
        rows: i32,
        encoded_k: i32,
        encoded_n: i32,
        encoded_words: i32,
        encoded_t_order: i32,
    ) {
        let k: i32 = encoded_k / 2i32;
        let n: i32 = encoded_n / 2i32;
        let words: i32 = encoded_words / 2i32;
        let t_order: i32 = encoded_t_order / 2i32;
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let b0: i32 = block_id.0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let f0: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let f1: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let lo_clamp: Tile<f32, { [BLOCK] }> = constant(-100.0f32, shape);
        let hi_clamp: Tile<f32, { [BLOCK] }> = constant(100.0f32, shape);
        let i0: Tile<i32, { [BLOCK] }> = constant(0i32, shape);
        let i1: Tile<i32, { [BLOCK] }> = constant(1i32, shape);
        let neg1: Tile<i32, { [BLOCK] }> = constant(-1i32, shape);
        let u0: Tile<u8, { [BLOCK] }> = constant(0u8, shape);

        let c0_base: i32 = k * words;
        let best_base: i32 = (k + 1i32) * words;
        let cand_base: i32 = (k + 2i32) * words;
        let piv_base: i32 = (k + 3i32) * words;
        let mut tok: Token = new_token_unordered();

        // 1. Store clamped, reliability-ordered LLRs in work_f[0..n].
        for j in 0i32..n {
            let ord_j: Tile<i32, { [BLOCK] }> = unsafe { load_col_i32::<BLOCK>(order, j, n, b0) };
            let lj: Tile<f32, { [BLOCK] }> = unsafe { gather_llr::<BLOCK>(llr, ord_j, n, b0) };
            let clamped: Tile<f32, { [BLOCK] }> = min_tile(max_tile(lj, lo_clamp), hi_clamp);
            tok = unsafe { store_f32_tok::<BLOCK>(work_f, j, rows, b0, clamped, tok) };
        }

        // Pack G with its columns in `order` into work_i[0 .. k * words].
        for r in 0i32..k {
            for w in 0i32..words {
                let mut acc: Tile<i32, { [BLOCK] }> = i0;
                let base_j: i32 = w * 32i32;
                let rem: i32 = n - base_j;
                let bits_in_w: i32 = if rem < 32i32 { rem } else { 32i32 };
                for bit in 0i32..bits_in_w {
                    let ord_j: Tile<i32, { [BLOCK] }> =
                        unsafe { load_col_i32::<BLOCK>(order, base_j + bit, n, b0) };
                    let g_val: Tile<u8, { [BLOCK] }> =
                        unsafe { gather_gm_u8::<BLOCK>(gm, r * n, ord_j) };
                    let is_one: Tile<bool, { [BLOCK] }> = ne_tile(g_val, u0);
                    let bit_mask: Tile<i32, { [BLOCK] }> = (1i32 << bit).broadcast(shape);
                    acc = acc | select(is_one, bit_mask, i0);
                }
                tok = unsafe { store_i32_tok::<BLOCK>(work_i, r * words + w, rows, b0, acc, tok) };
            }
        }

        // 2. Gauss-Jordan elimination over GF(2).
        for w in 0i32..words {
            tok = unsafe { store_i32_tok::<BLOCK>(work_i, c0_base + w, rows, b0, i0, tok) };
        }

        for i in 0i32..k {
            let mut piv: Tile<i32, { [BLOCK] }> = neg1;
            for w in 0i32..words {
                let rw: (Tile<i32, { [BLOCK] }>, Token) =
                    unsafe { load_i32_tok::<BLOCK>(work_i, i * words + w, rows, b0, tok) };
                tok = rw.1;
                let base_j: i32 = w * 32i32;
                let rem: i32 = n - base_j;
                let bits_in_w: i32 = if rem < 32i32 { rem } else { 32i32 };
                for bit in 0i32..bits_in_w {
                    let mask: Tile<i32, { [BLOCK] }> = (1i32 << bit).broadcast(shape);
                    let is_one: Tile<bool, { [BLOCK] }> = ne_tile(rw.0 & mask, i0);
                    let not_found: Tile<bool, { [BLOCK] }> = eq_tile(piv, neg1);
                    let take_cand: Tile<i32, { [BLOCK] }> =
                        select(is_one, (base_j + bit).broadcast(shape), neg1);
                    piv = select(not_found, take_cand, piv);
                }
            }

            tok = unsafe { store_i32_tok::<BLOCK>(work_i, piv_base + i, rows, b0, piv, tok) };
            let piv_w: Tile<i32, { [BLOCK] }> = piv / (32i32).broadcast(shape);
            let piv_b: Tile<i32, { [BLOCK] }> = piv - piv_w * (32i32).broadcast(shape);
            let piv_mask: Tile<i32, { [BLOCK] }> = i1 << piv_b;

            for r in 0i32..k {
                tok = if r != i {
                    let mut inner_tok: Token = tok;
                    let r_slot: Tile<i32, { [BLOCK] }> = (r * words).broadcast(shape) + piv_w;
                    let rw_piv: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
                        gather_i32_slot_tok::<BLOCK>(work_i, r_slot, rows, b0, inner_tok)
                    };
                    inner_tok = rw_piv.1;
                    let has_bit: Tile<bool, { [BLOCK] }> = ne_tile(rw_piv.0 & piv_mask, i0);
                    for w in 0i32..words {
                        let pi_w: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
                            load_i32_tok::<BLOCK>(work_i, i * words + w, rows, b0, inner_tok)
                        };
                        let r_w: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
                            load_i32_tok::<BLOCK>(work_i, r * words + w, rows, b0, pi_w.1)
                        };
                        let elim: Tile<i32, { [BLOCK] }> = select(has_bit, r_w.0 ^ pi_w.0, r_w.0);
                        inner_tok = unsafe {
                            store_i32_tok::<BLOCK>(work_i, r * words + w, rows, b0, elim, r_w.1)
                        };
                    }
                    inner_tok
                } else {
                    tok
                };
            }
        }

        // 3. Order 0: for each row i, if llr_ord[pivots[i]] > 0, XOR row i into c0.
        for i in 0i32..k {
            let piv_ld: (Tile<i32, { [BLOCK] }>, Token) =
                unsafe { load_i32_tok::<BLOCK>(work_i, piv_base + i, rows, b0, tok) };
            let l_piv: (Tile<f32, { [BLOCK] }>, Token) =
                unsafe { gather_f32_slot_tok::<BLOCK>(work_f, piv_ld.0, rows, b0, piv_ld.1) };
            tok = l_piv.1;
            let is_pos: Tile<bool, { [BLOCK] }> = gt_tile(l_piv.0, f0);
            for w in 0i32..words {
                let rw: (Tile<i32, { [BLOCK] }>, Token) =
                    unsafe { load_i32_tok::<BLOCK>(work_i, i * words + w, rows, b0, tok) };
                let c0w: (Tile<i32, { [BLOCK] }>, Token) =
                    unsafe { load_i32_tok::<BLOCK>(work_i, c0_base + w, rows, b0, rw.1) };
                let upd: Tile<i32, { [BLOCK] }> = select(is_pos, c0w.0 ^ rw.0, c0w.0);
                tok = unsafe { store_i32_tok::<BLOCK>(work_i, c0_base + w, rows, b0, upd, c0w.1) };
            }
        }

        // Score order-0 and copy c0 -> best.
        for w in 0i32..words {
            let c0w: (Tile<i32, { [BLOCK] }>, Token) =
                unsafe { load_i32_tok::<BLOCK>(work_i, c0_base + w, rows, b0, tok) };
            tok = unsafe { store_i32_tok::<BLOCK>(work_i, cand_base + w, rows, b0, c0w.0, c0w.1) };
        }
        let inf: Tile<f32, { [BLOCK] }> = constant(f32::INFINITY, shape);
        let init_s: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
            score_and_update::<BLOCK>(
                work_i, work_f, cand_base, best_base, words, n, rows, b0, inf, tok,
            )
        };
        let mut d_best: Tile<f32, { [BLOCK] }> = init_s.0;
        tok = init_s.1;

        // 4. Flip patterns of size 1..=t_order (for t_order <= 4).
        if t_order >= 1i32 {
            for i0_idx in 0i32..k {
                for w in 0i32..words {
                    let c0w: (Tile<i32, { [BLOCK] }>, Token) =
                        unsafe { load_i32_tok::<BLOCK>(work_i, c0_base + w, rows, b0, tok) };
                    let r0: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
                        load_i32_tok::<BLOCK>(work_i, i0_idx * words + w, rows, b0, c0w.1)
                    };
                    tok = unsafe {
                        store_i32_tok::<BLOCK>(work_i, cand_base + w, rows, b0, c0w.0 ^ r0.0, r0.1)
                    };
                }
                let s: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                    score_and_update::<BLOCK>(
                        work_i, work_f, cand_base, best_base, words, n, rows, b0, d_best, tok,
                    )
                };
                d_best = s.0;
                tok = s.1;
            }
        }

        if t_order >= 2i32 {
            for i0_idx in 0i32..k {
                for i1_idx in (i0_idx + 1i32)..k {
                    for w in 0i32..words {
                        let c0w: (Tile<i32, { [BLOCK] }>, Token) =
                            unsafe { load_i32_tok::<BLOCK>(work_i, c0_base + w, rows, b0, tok) };
                        let r0: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
                            load_i32_tok::<BLOCK>(work_i, i0_idx * words + w, rows, b0, c0w.1)
                        };
                        let r1: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
                            load_i32_tok::<BLOCK>(work_i, i1_idx * words + w, rows, b0, r0.1)
                        };
                        tok = unsafe {
                            store_i32_tok::<BLOCK>(
                                work_i,
                                cand_base + w,
                                rows,
                                b0,
                                c0w.0 ^ r0.0 ^ r1.0,
                                r1.1,
                            )
                        };
                    }
                    let s: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                        score_and_update::<BLOCK>(
                            work_i, work_f, cand_base, best_base, words, n, rows, b0, d_best, tok,
                        )
                    };
                    d_best = s.0;
                    tok = s.1;
                }
            }
        }

        if t_order >= 3i32 {
            for i0_idx in 0i32..k {
                for i1_idx in (i0_idx + 1i32)..k {
                    for i2_idx in (i1_idx + 1i32)..k {
                        for w in 0i32..words {
                            let c0w: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
                                load_i32_tok::<BLOCK>(work_i, c0_base + w, rows, b0, tok)
                            };
                            let r0: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
                                load_i32_tok::<BLOCK>(work_i, i0_idx * words + w, rows, b0, c0w.1)
                            };
                            let r1: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
                                load_i32_tok::<BLOCK>(work_i, i1_idx * words + w, rows, b0, r0.1)
                            };
                            let r2: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
                                load_i32_tok::<BLOCK>(work_i, i2_idx * words + w, rows, b0, r1.1)
                            };
                            tok = unsafe {
                                store_i32_tok::<BLOCK>(
                                    work_i,
                                    cand_base + w,
                                    rows,
                                    b0,
                                    c0w.0 ^ r0.0 ^ r1.0 ^ r2.0,
                                    r2.1,
                                )
                            };
                        }
                        let s: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                            score_and_update::<BLOCK>(
                                work_i, work_f, cand_base, best_base, words, n, rows, b0, d_best,
                                tok,
                            )
                        };
                        d_best = s.0;
                        tok = s.1;
                    }
                }
            }
        }

        if t_order >= 4i32 {
            for i0_idx in 0i32..k {
                for i1_idx in (i0_idx + 1i32)..k {
                    for i2_idx in (i1_idx + 1i32)..k {
                        for i3_idx in (i2_idx + 1i32)..k {
                            for w in 0i32..words {
                                let c0w: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
                                    load_i32_tok::<BLOCK>(work_i, c0_base + w, rows, b0, tok)
                                };
                                let r0: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
                                    load_i32_tok::<BLOCK>(
                                        work_i,
                                        i0_idx * words + w,
                                        rows,
                                        b0,
                                        c0w.1,
                                    )
                                };
                                let r1: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
                                    load_i32_tok::<BLOCK>(
                                        work_i,
                                        i1_idx * words + w,
                                        rows,
                                        b0,
                                        r0.1,
                                    )
                                };
                                let r2: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
                                    load_i32_tok::<BLOCK>(
                                        work_i,
                                        i2_idx * words + w,
                                        rows,
                                        b0,
                                        r1.1,
                                    )
                                };
                                let r3: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
                                    load_i32_tok::<BLOCK>(
                                        work_i,
                                        i3_idx * words + w,
                                        rows,
                                        b0,
                                        r2.1,
                                    )
                                };
                                tok = unsafe {
                                    store_i32_tok::<BLOCK>(
                                        work_i,
                                        cand_base + w,
                                        rows,
                                        b0,
                                        c0w.0 ^ r0.0 ^ r1.0 ^ r2.0 ^ r3.0,
                                        r3.1,
                                    )
                                };
                            }
                            let s: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                                score_and_update::<BLOCK>(
                                    work_i, work_f, cand_base, best_base, words, n, rows, b0,
                                    d_best, tok,
                                )
                            };
                            d_best = s.0;
                            tok = s.1;
                        }
                    }
                }
            }
        }

        // 5. Scatter best_bits back through `order` into `c_hat`.
        for w in 0i32..words {
            let bw: (Tile<i32, { [BLOCK] }>, Token) =
                unsafe { load_i32_tok::<BLOCK>(work_i, best_base + w, rows, b0, tok) };
            tok = bw.1;
            let base_j: i32 = w * 32i32;
            let rem: i32 = n - base_j;
            let bits_in_w: i32 = if rem < 32i32 { rem } else { 32i32 };
            for bit in 0i32..bits_in_w {
                let ord_j: Tile<i32, { [BLOCK] }> =
                    unsafe { load_col_i32::<BLOCK>(order, base_j + bit, n, b0) };
                let mask: Tile<i32, { [BLOCK] }> = (1i32 << bit).broadcast(shape);
                let bit_f: Tile<f32, { [BLOCK] }> = select(ne_tile(bw.0 & mask, i0), f1, f0);
                unsafe { scatter_out::<BLOCK>(c_hat, ord_j, n, b0, bit_f) };
            }
        }
    }
}

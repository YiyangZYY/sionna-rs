//! Fast Successive-Cancellation List (Fast-SCL) polar decoding as one fused
//! cutile-rs kernel.
//!
//! The maths and its readable version are in `../scl.rs` and `../boxplus.rs`,
//! which this kernel is tested against; Sionna's version is `PolarSCLDecoder`
//! in `sionna/phy/fec/polar/decoding.py`.
//!
//! Each kernel block decodes `BLOCK` codewords in parallel for `L` surviving
//! paths, replaying the precomputed Fast-SCL tape (`[tape_len, 8]` `i32` rows:
//! `[op, stage, off, length, slot_a, slot_b, slot_c, 0]`, padded with `op = -1`
//! to a multiple of 16 rows).
//!
//! Opcodes:
//! - `0`: `F`, `1`: `G`, `2`: `COMBINE`, `3`: `LEAF_FROZEN`, `4`: `LEAF_INFO`,
//! - `5`: `R0`, `6`: `REP`, `7`: `R1`, `-1`: `NOP`.

#[cutile::module]
pub mod scl_kernel {
    use cutile::core::*;

    unsafe fn load_slot<const BLOCK: i32>(
        base: *mut f32,
        slot: i32,
        rows: i32,
        b0: i32,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> = iota(shape) + (slot * rows + b0).broadcast(shape);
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

    unsafe fn store_slot<const BLOCK: i32>(
        base: *mut f32,
        slot: i32,
        rows: i32,
        b0: i32,
        val: Tile<f32, { [BLOCK] }>,
    ) {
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
                None,
                Latency::<0>,
            )
        };
    }

    /// Gathers `base[(parent * stride + pos) * rows + b]` where `parent` varies per codeword.
    unsafe fn gather_path<const BLOCK: i32>(
        base: *mut f32,
        parent: Tile<i32, { [BLOCK] }>,
        pos: i32,
        stride: i32,
        rows: i32,
        b0: i32,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let slot: Tile<i32, { [BLOCK] }> = parent * stride.broadcast(shape) + pos.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> =
            slot * rows.broadcast(shape) + iota(shape) + b0.broadcast(shape);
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

    unsafe fn load_col<const BLOCK: i32>(
        base: *const f32,
        col: i32,
        n: i32,
        b0: i32,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = b * n.broadcast(shape) + col.broadcast(shape);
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

    unsafe fn store_u8_out<const BLOCK: i32>(
        base: *mut u8,
        path_r: i32,
        col: i32,
        l_stride: i32,
        n: i32,
        b0: i32,
        val: Tile<f32, { [BLOCK] }>,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let row_stride: i32 = l_stride * n;
        let offs: Tile<i32, { [BLOCK] }> =
            b * row_stride.broadcast(shape) + (path_r * n + col).broadcast(shape);
        let p: PointerTile<*mut u8, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*mut u8, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*mut u8, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*mut u8, { [BLOCK] }> = ptrs.offset_tile(offs);
        let half: Tile<f32, { [BLOCK] }> = constant(0.5f32, shape);
        let u0: Tile<u8, { [BLOCK] }> = constant(0u8, shape);
        let u1: Tile<u8, { [BLOCK] }> = constant(1u8, shape);
        let bytes: Tile<u8, { [BLOCK] }> = select(gt_tile(val, half), u1, u0);
        unsafe {
            store_ptr_tko(
                ptrs,
                bytes,
                ordering::Relaxed,
                Some(scope::TileBlock),
                None,
                None,
                Latency::<0>,
            )
        };
    }

    unsafe fn store_pm_out<const BLOCK: i32>(
        base: *mut f32,
        path_r: i32,
        l_stride: i32,
        b0: i32,
        val: Tile<f32, { [BLOCK] }>,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = b * l_stride.broadcast(shape) + path_r.broadcast(shape);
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

    fn softplus<const BLOCK: i32>(x: Tile<f32, { [BLOCK] }>) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        max_tile(x, zero) + log(one + exp(zero - absf(x)))
    }

    fn boxplus<const BLOCK: i32>(
        x: Tile<f32, { [BLOCK] }>,
        y: Tile<f32, { [BLOCK] }>,
        llr_max: f32,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let hi: Tile<f32, { [BLOCK] }> = llr_max.broadcast(shape);
        let lo: Tile<f32, { [BLOCK] }> = zero - hi;
        let xc: Tile<f32, { [BLOCK] }> = min_tile(max_tile(x, lo), hi);
        let yc: Tile<f32, { [BLOCK] }> = min_tile(max_tile(y, lo), hi);
        let sx: Tile<f32, { [BLOCK] }> = select(lt_tile(xc, zero), zero - one, one);
        let sy: Tile<f32, { [BLOCK] }> = select(lt_tile(yc, zero), zero - one, one);
        let base: Tile<f32, { [BLOCK] }> = sx * sy * min_tile(absf(xc), absf(yc));
        base + softplus(zero - absf(xc + yc)) - softplus(zero - absf(xc - yc))
    }

    /// Decodes `BLOCK` codewords with Fast-SCL (`L` surviving paths).
    #[cutile::entry()]
    pub unsafe fn decode<const BLOCK: i32, const L: i32>(
        u_hat: *mut u8,
        pm_out: *mut f32,
        llr_ch: *const f32,
        tape: *const i32,
        llr_a: *mut f32,
        llr_b: *mut f32,
        uhat_a: *mut f32,
        uhat_b: *mut f32,
        bits_a: *mut f32,
        bits_b: *mut f32,
        llr_root: *mut f32,
        pm: *mut f32,
        pm_cand: *mut f32,
        rows: i32,
        n: i32,
        tape_len: i32,
        llr_max: f32,
    ) {
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let b0: i32 = block_id.0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let two: Tile<f32, { [BLOCK] }> = constant(2.0f32, shape);
        let inf: Tile<f32, { [BLOCK] }> = constant(f32::INFINITY, shape);
        let hi: Tile<f32, { [BLOCK] }> = llr_max.broadcast(shape);
        let lo: Tile<f32, { [BLOCK] }> = zero - hi;
        let l_tile: Tile<i32, { [BLOCK] }> = L.broadcast(shape);

        let mut num_stages: i32 = 0i32;
        let mut m_pow: i32 = 1i32;
        while m_pow < n {
            m_pow = m_pow * 2i32;
            num_stages = num_stages + 1i32;
        }
        let uhat_stride: i32 = 2i32 * n;

        // Clamp channel LLRs (-logits) once into `llr_root`.
        for i in 0i32..n {
            let logit: Tile<f32, { [BLOCK] }> = unsafe { load_col::<BLOCK>(llr_ch, i, n, b0) };
            let clamped: Tile<f32, { [BLOCK] }> = min_tile(max_tile(zero - logit, lo), hi);
            unsafe { store_slot::<BLOCK>(llr_root, i, rows, b0, clamped) };
        }

        // Initialise path metrics: path 0 is live (0.0), paths 1..L are dead (+inf).
        for p_idx in 0i32..L {
            let init_pm: Tile<f32, { [BLOCK] }> = if p_idx == 0i32 { zero } else { inf };
            unsafe { store_slot::<BLOCK>(pm, p_idx, rows, b0, init_pm) };
        }
        // Zero `bits_a` so frozen positions default to 0.
        for p_idx in 0i32..L {
            for i in 0i32..n {
                unsafe { store_slot::<BLOCK>(bits_a, p_idx * n + i, rows, b0, zero) };
            }
        }

        let tape_base: PointerTile<*const i32, { [] }> = pointer_to_tile(tape);
        let mut buf: i32 = 0i32;

        for pc in 0i32..tape_len {
            let base_i: i32 = pc * 8i32;
            let o0: Tile<i32, { [] }> = scalar_to_tile(base_i);
            let p0: PointerTile<*const i32, { [] }> = tape_base.offset_tile(o0);
            let op_t: (Tile<i32, { [] }>, Token) = unsafe {
                load_ptr_tko(
                    p0,
                    ordering::Weak,
                    None::<scope::TileBlock>,
                    None,
                    None,
                    None,
                    Latency::<0>,
                )
            };
            let op: i32 = tile_to_scalar(op_t.0);

            let o1: Tile<i32, { [] }> = scalar_to_tile(base_i + 1i32);
            let p1: PointerTile<*const i32, { [] }> = tape_base.offset_tile(o1);
            let stage_t: (Tile<i32, { [] }>, Token) = unsafe {
                load_ptr_tko(
                    p1,
                    ordering::Weak,
                    None::<scope::TileBlock>,
                    None,
                    None,
                    None,
                    Latency::<0>,
                )
            };
            let stage: i32 = tile_to_scalar(stage_t.0);

            let o2: Tile<i32, { [] }> = scalar_to_tile(base_i + 2i32);
            let p2: PointerTile<*const i32, { [] }> = tape_base.offset_tile(o2);
            let off_t: (Tile<i32, { [] }>, Token) = unsafe {
                load_ptr_tko(
                    p2,
                    ordering::Weak,
                    None::<scope::TileBlock>,
                    None,
                    None,
                    None,
                    Latency::<0>,
                )
            };
            let off: i32 = tile_to_scalar(off_t.0);

            let o3: Tile<i32, { [] }> = scalar_to_tile(base_i + 3i32);
            let p3: PointerTile<*const i32, { [] }> = tape_base.offset_tile(o3);
            let len_t: (Tile<i32, { [] }>, Token) = unsafe {
                load_ptr_tko(
                    p3,
                    ordering::Weak,
                    None::<scope::TileBlock>,
                    None,
                    None,
                    None,
                    Latency::<0>,
                )
            };
            let length: i32 = tile_to_scalar(len_t.0);

            let o4: Tile<i32, { [] }> = scalar_to_tile(base_i + 4i32);
            let p4: PointerTile<*const i32, { [] }> = tape_base.offset_tile(o4);
            let sa_t: (Tile<i32, { [] }>, Token) = unsafe {
                load_ptr_tko(
                    p4,
                    ordering::Weak,
                    None::<scope::TileBlock>,
                    None,
                    None,
                    None,
                    Latency::<0>,
                )
            };
            let slot_a: i32 = tile_to_scalar(sa_t.0);

            let o5: Tile<i32, { [] }> = scalar_to_tile(base_i + 5i32);
            let p5: PointerTile<*const i32, { [] }> = tape_base.offset_tile(o5);
            let sb_t: (Tile<i32, { [] }>, Token) = unsafe {
                load_ptr_tko(
                    p5,
                    ordering::Weak,
                    None::<scope::TileBlock>,
                    None,
                    None,
                    None,
                    Latency::<0>,
                )
            };
            let slot_b: i32 = tile_to_scalar(sb_t.0);

            let o6: Tile<i32, { [] }> = scalar_to_tile(base_i + 6i32);
            let p6: PointerTile<*const i32, { [] }> = tape_base.offset_tile(o6);
            let sc_t: (Tile<i32, { [] }>, Token) = unsafe {
                load_ptr_tko(
                    p6,
                    ordering::Weak,
                    None::<scope::TileBlock>,
                    None,
                    None,
                    None,
                    Latency::<0>,
                )
            };
            let slot_c: i32 = tile_to_scalar(sc_t.0);

            let llr_cur: *mut f32 = if buf == 0i32 { llr_a } else { llr_b };
            let llr_nxt: *mut f32 = if buf == 0i32 { llr_b } else { llr_a };
            let uhat_cur: *mut f32 = if buf == 0i32 { uhat_a } else { uhat_b };
            let uhat_nxt: *mut f32 = if buf == 0i32 { uhat_b } else { uhat_a };
            let bits_cur: *mut f32 = if buf == 0i32 { bits_a } else { bits_b };
            let bits_nxt: *mut f32 = if buf == 0i32 { bits_b } else { bits_a };

            let half: i32 = length / 2i32;

            if op == 0i32 {
                // F
                for p_idx in 0i32..L {
                    let p_llr: i32 = p_idx * n;
                    for i in 0i32..half {
                        let x: Tile<f32, { [BLOCK] }> = if stage == num_stages {
                            unsafe { load_slot::<BLOCK>(llr_root, off + i, rows, b0) }
                        } else {
                            unsafe { load_slot::<BLOCK>(llr_cur, p_llr + slot_a + i, rows, b0) }
                        };
                        let y: Tile<f32, { [BLOCK] }> = if stage == num_stages {
                            unsafe { load_slot::<BLOCK>(llr_root, off + half + i, rows, b0) }
                        } else {
                            unsafe {
                                load_slot::<BLOCK>(llr_cur, p_llr + slot_a + half + i, rows, b0)
                            }
                        };
                        let f: Tile<f32, { [BLOCK] }> = boxplus::<BLOCK>(x, y, llr_max);
                        unsafe { store_slot::<BLOCK>(llr_cur, p_llr + slot_b + i, rows, b0, f) };
                    }
                }
            } else if op == 1i32 {
                // G
                for p_idx in 0i32..L {
                    let p_llr: i32 = p_idx * n;
                    let p_uhat: i32 = p_idx * uhat_stride;
                    for i in 0i32..half {
                        let x: Tile<f32, { [BLOCK] }> = if stage == num_stages {
                            unsafe { load_slot::<BLOCK>(llr_root, off + i, rows, b0) }
                        } else {
                            unsafe { load_slot::<BLOCK>(llr_cur, p_llr + slot_a + i, rows, b0) }
                        };
                        let y: Tile<f32, { [BLOCK] }> = if stage == num_stages {
                            unsafe { load_slot::<BLOCK>(llr_root, off + half + i, rows, b0) }
                        } else {
                            unsafe {
                                load_slot::<BLOCK>(llr_cur, p_llr + slot_a + half + i, rows, b0)
                            }
                        };
                        let u: Tile<f32, { [BLOCK] }> = if stage == 1i32 {
                            unsafe { load_slot::<BLOCK>(bits_cur, p_llr + off + i, rows, b0) }
                        } else {
                            unsafe { load_slot::<BLOCK>(uhat_cur, p_uhat + slot_c + i, rows, b0) }
                        };
                        let g: Tile<f32, { [BLOCK] }> = (one - two * u) * x + y;
                        unsafe { store_slot::<BLOCK>(llr_cur, p_llr + slot_b + i, rows, b0, g) };
                    }
                }
            } else if op == 2i32 {
                // COMBINE
                for p_idx in 0i32..L {
                    let p_llr: i32 = p_idx * n;
                    let p_uhat: i32 = p_idx * uhat_stride;
                    for i in 0i32..half {
                        let ul: Tile<f32, { [BLOCK] }> = if stage == 1i32 {
                            unsafe { load_slot::<BLOCK>(bits_cur, p_llr + off + i, rows, b0) }
                        } else {
                            unsafe { load_slot::<BLOCK>(uhat_cur, p_uhat + slot_a + i, rows, b0) }
                        };
                        let ur: Tile<f32, { [BLOCK] }> = if stage == 1i32 {
                            unsafe {
                                load_slot::<BLOCK>(bits_cur, p_llr + off + half + i, rows, b0)
                            }
                        } else {
                            unsafe {
                                load_slot::<BLOCK>(uhat_cur, p_uhat + slot_a + half + i, rows, b0)
                            }
                        };
                        unsafe {
                            store_slot::<BLOCK>(
                                uhat_cur,
                                p_uhat + slot_b + i,
                                rows,
                                b0,
                                absf(ul - ur),
                            )
                        };
                        unsafe {
                            store_slot::<BLOCK>(uhat_cur, p_uhat + slot_b + half + i, rows, b0, ur)
                        };
                    }
                }
            } else if op == 3i32 {
                // LEAF_FROZEN
                for p_idx in 0i32..L {
                    let lv: Tile<f32, { [BLOCK] }> =
                        unsafe { load_slot::<BLOCK>(llr_cur, p_idx * n + slot_a, rows, b0) };
                    let cur_pm: Tile<f32, { [BLOCK] }> =
                        unsafe { load_slot::<BLOCK>(pm, p_idx, rows, b0) };
                    unsafe {
                        store_slot::<BLOCK>(pm, p_idx, rows, b0, cur_pm + softplus(zero - lv))
                    };
                    unsafe { store_slot::<BLOCK>(bits_cur, p_idx * n + off, rows, b0, zero) };
                }
            } else if op == 5i32 {
                // R0
                for p_idx in 0i32..L {
                    let p_llr: i32 = p_idx * n;
                    let p_uhat: i32 = p_idx * uhat_stride;
                    let mut cur_pm: Tile<f32, { [BLOCK] }> =
                        unsafe { load_slot::<BLOCK>(pm, p_idx, rows, b0) };
                    for i in 0i32..length {
                        let lv: Tile<f32, { [BLOCK] }> = if stage == num_stages {
                            unsafe { load_slot::<BLOCK>(llr_root, off + i, rows, b0) }
                        } else {
                            unsafe { load_slot::<BLOCK>(llr_cur, p_llr + slot_a + i, rows, b0) }
                        };
                        cur_pm = cur_pm + softplus(zero - lv);
                        if stage < num_stages {
                            unsafe {
                                store_slot::<BLOCK>(uhat_cur, p_uhat + slot_b + i, rows, b0, zero)
                            };
                        }
                        unsafe { store_slot::<BLOCK>(bits_cur, p_llr + off + i, rows, b0, zero) };
                    }
                    unsafe { store_slot::<BLOCK>(pm, p_idx, rows, b0, cur_pm) };
                }
            } else if op == 4i32 || op == 6i32 || op == 7i32 {
                // Splitting ops: LEAF_INFO (4), REP (6), R1 (7).
                // 1. Compute 2*L candidate path metrics into `pm_cand`.
                for p_idx in 0i32..L {
                    let p_llr: i32 = p_idx * n;
                    let base_pm: Tile<f32, { [BLOCK] }> =
                        unsafe { load_slot::<BLOCK>(pm, p_idx, rows, b0) };
                    if op == 4i32 {
                        let lv: Tile<f32, { [BLOCK] }> =
                            unsafe { load_slot::<BLOCK>(llr_cur, p_llr + slot_a, rows, b0) };
                        unsafe {
                            store_slot::<BLOCK>(
                                pm_cand,
                                p_idx,
                                rows,
                                b0,
                                base_pm + softplus(zero - lv),
                            )
                        };
                        unsafe {
                            store_slot::<BLOCK>(
                                pm_cand,
                                L + p_idx,
                                rows,
                                b0,
                                base_pm + softplus(lv),
                            )
                        };
                    } else if op == 6i32 {
                        let mut pm0: Tile<f32, { [BLOCK] }> = base_pm;
                        let mut pm1: Tile<f32, { [BLOCK] }> = base_pm;
                        for i in 0i32..length {
                            let lv: Tile<f32, { [BLOCK] }> = if stage == num_stages {
                                unsafe { load_slot::<BLOCK>(llr_root, off + i, rows, b0) }
                            } else {
                                unsafe { load_slot::<BLOCK>(llr_cur, p_llr + slot_a + i, rows, b0) }
                            };
                            pm0 = pm0 + softplus(zero - lv);
                            pm1 = pm1 + softplus(lv);
                        }
                        unsafe { store_slot::<BLOCK>(pm_cand, p_idx, rows, b0, pm0) };
                        unsafe { store_slot::<BLOCK>(pm_cand, L + p_idx, rows, b0, pm1) };
                    } else {
                        // R1: pm0 = base + sum(softplus(-|lv|)), pm1 = pm0 + min(|lv|)
                        let mut sure: Tile<f32, { [BLOCK] }> = base_pm;
                        let mut delta: Tile<f32, { [BLOCK] }> = inf;
                        for i in 0i32..length {
                            let lv: Tile<f32, { [BLOCK] }> = if stage == num_stages {
                                unsafe { load_slot::<BLOCK>(llr_root, off + i, rows, b0) }
                            } else {
                                unsafe { load_slot::<BLOCK>(llr_cur, p_llr + slot_a + i, rows, b0) }
                            };
                            let a: Tile<f32, { [BLOCK] }> = absf(lv);
                            sure = sure + softplus(zero - a);
                            delta = min_tile(delta, a);
                        }
                        unsafe { store_slot::<BLOCK>(pm_cand, p_idx, rows, b0, sure) };
                        unsafe { store_slot::<BLOCK>(pm_cand, L + p_idx, rows, b0, sure + delta) };
                    }
                }

                // 2. Select L smallest candidates and copy survivors to `*_nxt`.
                for r in 0i32..L {
                    let mut best_pm: Tile<f32, { [BLOCK] }> = inf;
                    let mut best_c: Tile<i32, { [BLOCK] }> = constant(0i32, shape);
                    for c in 0i32..(2i32 * L) {
                        let c_pm: Tile<f32, { [BLOCK] }> =
                            unsafe { load_slot::<BLOCK>(pm_cand, c, rows, b0) };
                        let better: Tile<bool, { [BLOCK] }> = lt_tile(c_pm, best_pm);
                        best_pm = select(better, c_pm, best_pm);
                        best_c = select(better, c.broadcast(shape), best_c);
                    }
                    // Invalidate chosen candidate so it is not picked again.
                    for c in 0i32..(2i32 * L) {
                        let c_pm: Tile<f32, { [BLOCK] }> =
                            unsafe { load_slot::<BLOCK>(pm_cand, c, rows, b0) };
                        let chosen: Tile<bool, { [BLOCK] }> = eq_tile(best_c, c.broadcast(shape));
                        unsafe {
                            store_slot::<BLOCK>(pm_cand, c, rows, b0, select(chosen, inf, c_pm))
                        };
                    }
                    unsafe { store_slot::<BLOCK>(pm, r, rows, b0, best_pm) };

                    let is_one: Tile<bool, { [BLOCK] }> = ge_tile(best_c, l_tile);
                    let parent: Tile<i32, { [BLOCK] }> = select(is_one, best_c - l_tile, best_c);
                    let dec_f: Tile<f32, { [BLOCK] }> = select(is_one, one, zero);

                    // Copy parent's workspace into survivor slot `r`.
                    let r_llr: i32 = r * n;
                    let r_uhat: i32 = r * uhat_stride;
                    for i in 0i32..(n - 1i32) {
                        let v: Tile<f32, { [BLOCK] }> =
                            unsafe { gather_path::<BLOCK>(llr_cur, parent, i, n, rows, b0) };
                        unsafe { store_slot::<BLOCK>(llr_nxt, r_llr + i, rows, b0, v) };
                    }
                    for i in 0i32..(2i32 * n - 4i32) {
                        let v: Tile<f32, { [BLOCK] }> = unsafe {
                            gather_path::<BLOCK>(uhat_cur, parent, i, uhat_stride, rows, b0)
                        };
                        unsafe { store_slot::<BLOCK>(uhat_nxt, r_uhat + i, rows, b0, v) };
                    }
                    for i in 0i32..off {
                        let v: Tile<f32, { [BLOCK] }> =
                            unsafe { gather_path::<BLOCK>(bits_cur, parent, i, n, rows, b0) };
                        unsafe { store_slot::<BLOCK>(bits_nxt, r_llr + i, rows, b0, v) };
                    }

                    // Apply this op's decision to survivor `r`.
                    if op == 4i32 {
                        unsafe { store_slot::<BLOCK>(bits_nxt, r_llr + off, rows, b0, dec_f) };
                    } else if op == 6i32 {
                        for i in 0i32..length {
                            if stage < num_stages {
                                unsafe {
                                    store_slot::<BLOCK>(
                                        uhat_nxt,
                                        r_uhat + slot_b + i,
                                        rows,
                                        b0,
                                        dec_f,
                                    )
                                };
                            }
                            unsafe {
                                store_slot::<BLOCK>(bits_nxt, r_llr + off + i, rows, b0, zero)
                            };
                        }
                        unsafe {
                            store_slot::<BLOCK>(
                                bits_nxt,
                                r_llr + off + length - 1i32,
                                rows,
                                b0,
                                dec_f,
                            )
                        };
                    } else {
                        // R1: find weakest bit index `weak_j`, write hard decision (flipped at weak_j if is_one),
                        // then polar-transform `bits_nxt[r, off..off+length]` in place.
                        let mut min_abs: Tile<f32, { [BLOCK] }> = inf;
                        let mut weak_j: Tile<i32, { [BLOCK] }> = constant(0i32, shape);
                        for i in 0i32..length {
                            let lv: Tile<f32, { [BLOCK] }> = if stage == num_stages {
                                unsafe { load_slot::<BLOCK>(llr_root, off + i, rows, b0) }
                            } else {
                                unsafe {
                                    gather_path::<BLOCK>(llr_cur, parent, slot_a + i, n, rows, b0)
                                }
                            };
                            let a: Tile<f32, { [BLOCK] }> = absf(lv);
                            let smaller: Tile<bool, { [BLOCK] }> = lt_tile(a, min_abs);
                            min_abs = select(smaller, a, min_abs);
                            weak_j = select(smaller, i.broadcast(shape), weak_j);
                        }
                        let mut r1_tok: Token = new_token_unordered();
                        for i in 0i32..length {
                            let lv: Tile<f32, { [BLOCK] }> = if stage == num_stages {
                                unsafe { load_slot::<BLOCK>(llr_root, off + i, rows, b0) }
                            } else {
                                unsafe {
                                    gather_path::<BLOCK>(llr_cur, parent, slot_a + i, n, rows, b0)
                                }
                            };
                            let hard: Tile<f32, { [BLOCK] }> = select(lt_tile(lv, zero), one, zero);
                            let is_weak: Tile<bool, { [BLOCK] }> =
                                eq_tile(weak_j, i.broadcast(shape));
                            let flip: Tile<f32, { [BLOCK] }> =
                                select(is_one, select(is_weak, one, zero), zero);
                            let c_bit: Tile<f32, { [BLOCK] }> = absf(hard - flip);
                            if stage < num_stages {
                                unsafe {
                                    store_slot::<BLOCK>(
                                        uhat_nxt,
                                        r_uhat + slot_b + i,
                                        rows,
                                        b0,
                                        c_bit,
                                    )
                                };
                            }
                            r1_tok = unsafe {
                                store_slot_tok::<BLOCK>(
                                    bits_nxt,
                                    r_llr + off + i,
                                    rows,
                                    b0,
                                    c_bit,
                                    r1_tok,
                                )
                            };
                        }
                        // In-place polar transform of `bits_nxt[r, off..off+length]`.
                        for st in 0i32..stage {
                            let stride: i32 = 1i32 << st;
                            let step: i32 = stride * 2i32;
                            let blocks: i32 = length / step;
                            for blk in 0i32..blocks {
                                let base_pos: i32 = off + blk * step;
                                for j in 0i32..stride {
                                    let l0: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                                        load_slot_tok::<BLOCK>(
                                            bits_nxt,
                                            r_llr + base_pos + j,
                                            rows,
                                            b0,
                                            r1_tok,
                                        )
                                    };
                                    let b0_v: Tile<f32, { [BLOCK] }> = l0.0;
                                    r1_tok = l0.1;
                                    let l1: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                                        load_slot_tok::<BLOCK>(
                                            bits_nxt,
                                            r_llr + base_pos + stride + j,
                                            rows,
                                            b0,
                                            r1_tok,
                                        )
                                    };
                                    let b1_v: Tile<f32, { [BLOCK] }> = l1.0;
                                    r1_tok = l1.1;
                                    r1_tok = unsafe {
                                        store_slot_tok::<BLOCK>(
                                            bits_nxt,
                                            r_llr + base_pos + j,
                                            rows,
                                            b0,
                                            absf(b0_v - b1_v),
                                            r1_tok,
                                        )
                                    };
                                }
                            }
                        }
                    }
                }
            }

            buf = if op == 4i32 || op == 6i32 || op == 7i32 {
                1i32 - buf
            } else {
                buf
            };
        }

        // Write final L paths sorted by `pm` (ascending) to `u_hat` and `pm_out`.
        let bits_final: *mut f32 = if buf == 0i32 { bits_a } else { bits_b };
        for r in 0i32..L {
            let mut best_pm: Tile<f32, { [BLOCK] }> = inf;
            let mut best_p: Tile<i32, { [BLOCK] }> = constant(0i32, shape);
            for p_idx in 0i32..L {
                let p_pm: Tile<f32, { [BLOCK] }> =
                    unsafe { load_slot::<BLOCK>(pm, p_idx, rows, b0) };
                let better: Tile<bool, { [BLOCK] }> = lt_tile(p_pm, best_pm);
                best_pm = select(better, p_pm, best_pm);
                best_p = select(better, p_idx.broadcast(shape), best_p);
            }
            for p_idx in 0i32..L {
                let p_pm: Tile<f32, { [BLOCK] }> =
                    unsafe { load_slot::<BLOCK>(pm, p_idx, rows, b0) };
                let chosen: Tile<bool, { [BLOCK] }> = eq_tile(best_p, p_idx.broadcast(shape));
                unsafe { store_slot::<BLOCK>(pm, p_idx, rows, b0, select(chosen, inf, p_pm)) };
            }
            unsafe { store_pm_out::<BLOCK>(pm_out, r, L, b0, best_pm) };
            for i in 0i32..n {
                let b_val: Tile<f32, { [BLOCK] }> =
                    unsafe { gather_path::<BLOCK>(bits_final, best_p, i, n, rows, b0) };
                unsafe { store_u8_out::<BLOCK>(u_hat, r, i, L, n, b0, b_val) };
            }
        }
    }
}

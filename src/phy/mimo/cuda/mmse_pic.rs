//! MMSE-PIC MIMO detector as one fused cutile-rs kernel.
//!
//! Matches `../mmse_pic.rs` (`mmse_pic_loop`). Runs all `num_iter` self-iterations
//! in a single kernel launch using the exact Woodbury + Cholesky identity
//! `M = I + S G_r S`, `A^{-1} = I - G_r S M^{-1} S`.

#[cutile::module]
pub mod mmse_pic_kernel {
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

    fn log_sigmoid_tile<const BLOCK: i32>(x: Tile<f32, { [BLOCK] }>) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let neg_x: Tile<f32, { [BLOCK] }> = zero - x;
        let sp: Tile<f32, { [BLOCK] }> = max_tile(neg_x, zero) + log(one + exp(zero - absf(x)));
        zero - sp
    }

    #[cutile::entry()]
    pub unsafe fn detect<const BLOCK: i32, const MAXLOG: i32>(
        out_llr_e: *mut f32,
        y_mf: *mut f32,
        g: *mut f32,
        gr: *mut f32,
        llr_a_init: *mut f32,
        points: *mut f32,
        work: *mut f32,
        rows: i32,
        encoded_s: i32,
        encoded_num_bits: i32,
        encoded_p: i32,
        encoded_num_iter: i32,
        epsilon: f32,
    ) {
        let s: i32 = encoded_s / 2i32;
        let num_bits: i32 = encoded_num_bits / 2i32;
        let p: i32 = encoded_p / 2i32;
        let num_iter: i32 = encoded_num_iter / 2i32;
        let b0: i32 = get_tile_block_id().0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let neg_one: Tile<f32, { [BLOCK] }> = constant(-1.0f32, shape);
        let eps_chol: Tile<f32, { [BLOCK] }> = constant(1.0e-30f32, shape);
        let neg_inf: Tile<f32, { [BLOCK] }> = constant(-1.0e30f32, shape);
        let init_thresh: Tile<f32, { [BLOCK] }> = constant(-0.5e30f32, shape);
        let eps_t: Tile<f32, { [BLOCK] }> = epsilon.broadcast(shape);

        let n: i32 = 2i32 * s;
        let nn: i32 = n * n;
        let sk: i32 = s * num_bits;
        let y_stride: i32 = 2i32 * s;
        let g_stride: i32 = 2i32 * s * s;

        let llr_d_off: i32 = 0i32;
        let llr_a_off: i32 = sk;
        let xre_off: i32 = llr_a_off + sk;
        let xim_off: i32 = xre_off + s;
        let vx_off: i32 = xim_off + s;
        let sv_off: i32 = vx_off + n;
        let gxre_off: i32 = sv_off + n;
        let gxim_off: i32 = gxre_off + s;
        let m_off: i32 = gxim_off + s;
        let linv_off: i32 = m_off + nn;
        let minv_off: i32 = linv_off + nn;
        let ainv_off: i32 = minv_off + nn;
        let sl_off: i32 = ainv_off + nn;

        let mut tok: Token = new_token_unordered();
        for i in 0i32..sk {
            let v: Tile<f32, { [BLOCK] }> = unsafe { load_row::<BLOCK>(llr_a_init, sk, i, b0) };
            tok = unsafe { store_slot_tok::<BLOCK>(work, llr_d_off + i, rows, b0, v, tok) };
        }

        for _iter in 0i32..num_iter {
            for i in 0i32..sk {
                let ld: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work, llr_d_off + i, rows, b0, tok) };
                tok = ld.1;
                tok = unsafe { store_slot_tok::<BLOCK>(work, llr_a_off + i, rows, b0, ld.0, tok) };
            }

            // 1. Soft symbols (x_hat, var_x)
            for st in 0i32..s {
                let mut max_l: Tile<f32, { [BLOCK] }> = neg_inf;
                for pt in 0i32..p {
                    let mut lg: Tile<f32, { [BLOCK] }> = zero;
                    for bit in 0i32..num_bits {
                        let shift: i32 = num_bits - 1i32 - bit;
                        let is_one: i32 = (pt >> shift) & 1i32;
                        let ld: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                            load_slot_tok::<BLOCK>(
                                work,
                                llr_a_off + st * num_bits + bit,
                                rows,
                                b0,
                                tok,
                            )
                        };
                        tok = ld.1;
                        let signed_v: Tile<f32, { [BLOCK] }> =
                            if is_one == 1i32 { ld.0 } else { zero - ld.0 };
                        lg = lg + log_sigmoid_tile::<BLOCK>(signed_v);
                    }
                    tok = unsafe { store_slot_tok::<BLOCK>(work, sl_off + pt, rows, b0, lg, tok) };
                    max_l = max_tile(max_l, lg);
                }

                let mut sum_w: Tile<f32, { [BLOCK] }> = zero;
                let mut mean_re: Tile<f32, { [BLOCK] }> = zero;
                let mut mean_im: Tile<f32, { [BLOCK] }> = zero;
                for pt in 0i32..p {
                    let ld: (Tile<f32, { [BLOCK] }>, Token) =
                        unsafe { load_slot_tok::<BLOCK>(work, sl_off + pt, rows, b0, tok) };
                    tok = ld.1;
                    let w: Tile<f32, { [BLOCK] }> = exp(ld.0 - max_l);
                    let p_re: Tile<f32, { [BLOCK] }> =
                        unsafe { load_scalar_broadcast::<BLOCK>(points, 2i32 * pt) };
                    let p_im: Tile<f32, { [BLOCK] }> =
                        unsafe { load_scalar_broadcast::<BLOCK>(points, 2i32 * pt + 1i32) };
                    sum_w = sum_w + w;
                    mean_re = mean_re + w * p_re;
                    mean_im = mean_im + w * p_im;
                }
                mean_re = mean_re / sum_w;
                mean_im = mean_im / sum_w;

                let mut var_s: Tile<f32, { [BLOCK] }> = zero;
                for pt in 0i32..p {
                    let ld: (Tile<f32, { [BLOCK] }>, Token) =
                        unsafe { load_slot_tok::<BLOCK>(work, sl_off + pt, rows, b0, tok) };
                    tok = ld.1;
                    let w: Tile<f32, { [BLOCK] }> = exp(ld.0 - max_l) / sum_w;
                    let p_re: Tile<f32, { [BLOCK] }> =
                        unsafe { load_scalar_broadcast::<BLOCK>(points, 2i32 * pt) };
                    let p_im: Tile<f32, { [BLOCK] }> =
                        unsafe { load_scalar_broadcast::<BLOCK>(points, 2i32 * pt + 1i32) };
                    let dr: Tile<f32, { [BLOCK] }> = p_re - mean_re;
                    let di: Tile<f32, { [BLOCK] }> = p_im - mean_im;
                    var_s = var_s + w * (dr * dr + di * di);
                }

                let sv: Tile<f32, { [BLOCK] }> =
                    sqrt(max_tile(var_s, zero), rounding::NearestEven, ftz::Disabled);
                tok =
                    unsafe { store_slot_tok::<BLOCK>(work, xre_off + st, rows, b0, mean_re, tok) };
                tok =
                    unsafe { store_slot_tok::<BLOCK>(work, xim_off + st, rows, b0, mean_im, tok) };
                tok = unsafe { store_slot_tok::<BLOCK>(work, vx_off + st, rows, b0, var_s, tok) };
                tok =
                    unsafe { store_slot_tok::<BLOCK>(work, vx_off + st + s, rows, b0, var_s, tok) };
                tok = unsafe { store_slot_tok::<BLOCK>(work, sv_off + st, rows, b0, sv, tok) };
                tok = unsafe { store_slot_tok::<BLOCK>(work, sv_off + st + s, rows, b0, sv, tok) };
            }

            // 2. G @ x_hat
            for i in 0i32..s {
                let mut sr: Tile<f32, { [BLOCK] }> = zero;
                let mut si: Tile<f32, { [BLOCK] }> = zero;
                for j in 0i32..s {
                    let idx: i32 = 2i32 * (i * s + j);
                    let gr_ij: Tile<f32, { [BLOCK] }> =
                        unsafe { load_row::<BLOCK>(g, g_stride, idx, b0) };
                    let gi_ij: Tile<f32, { [BLOCK] }> =
                        unsafe { load_row::<BLOCK>(g, g_stride, idx + 1i32, b0) };
                    let ld_r: (Tile<f32, { [BLOCK] }>, Token) =
                        unsafe { load_slot_tok::<BLOCK>(work, xre_off + j, rows, b0, tok) };
                    tok = ld_r.1;
                    let ld_i: (Tile<f32, { [BLOCK] }>, Token) =
                        unsafe { load_slot_tok::<BLOCK>(work, xim_off + j, rows, b0, tok) };
                    tok = ld_i.1;
                    sr = sr + (gr_ij * ld_r.0 - gi_ij * ld_i.0);
                    si = si + (gr_ij * ld_i.0 + gi_ij * ld_r.0);
                }
                tok = unsafe { store_slot_tok::<BLOCK>(work, gxre_off + i, rows, b0, sr, tok) };
                tok = unsafe { store_slot_tok::<BLOCK>(work, gxim_off + i, rows, b0, si, tok) };
            }

            // 3. M = I + S G_r S, Cholesky M = L L^T
            for i in 0i32..n {
                let ld_i: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work, sv_off + i, rows, b0, tok) };
                tok = ld_i.1;
                for j in 0i32..n {
                    let ld_j: (Tile<f32, { [BLOCK] }>, Token) =
                        unsafe { load_slot_tok::<BLOCK>(work, sv_off + j, rows, b0, tok) };
                    tok = ld_j.1;
                    let gr_ij: Tile<f32, { [BLOCK] }> =
                        unsafe { load_row::<BLOCK>(gr, nn, i * n + j, b0) };
                    let mut val: Tile<f32, { [BLOCK] }> = ld_i.0 * gr_ij * ld_j.0;
                    if i == j {
                        val = val + one;
                    }
                    tok = unsafe {
                        store_slot_tok::<BLOCK>(work, m_off + i * n + j, rows, b0, val, tok)
                    };
                }
            }

            for i in 0i32..n {
                for j in 0i32..(i + 1i32) {
                    let ld_s: (Tile<f32, { [BLOCK] }>, Token) =
                        unsafe { load_slot_tok::<BLOCK>(work, m_off + i * n + j, rows, b0, tok) };
                    let mut sum: Tile<f32, { [BLOCK] }> = ld_s.0;
                    tok = ld_s.1;
                    for kk in 0i32..j {
                        let ld1: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                            load_slot_tok::<BLOCK>(work, m_off + i * n + kk, rows, b0, tok)
                        };
                        tok = ld1.1;
                        let ld2: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                            load_slot_tok::<BLOCK>(work, m_off + j * n + kk, rows, b0, tok)
                        };
                        tok = ld2.1;
                        sum = sum - ld1.0 * ld2.0;
                    }
                    let out_v: Tile<f32, { [BLOCK] }> = if i == j {
                        sqrt(
                            max_tile(sum, eps_chol),
                            rounding::NearestEven,
                            ftz::Disabled,
                        )
                    } else {
                        let ld_d: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                            load_slot_tok::<BLOCK>(work, m_off + j * n + j, rows, b0, tok)
                        };
                        tok = ld_d.1;
                        sum / ld_d.0
                    };
                    tok = unsafe {
                        store_slot_tok::<BLOCK>(work, m_off + i * n + j, rows, b0, out_v, tok)
                    };
                }
            }

            for j in 0i32..n {
                let ld_d: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work, m_off + j * n + j, rows, b0, tok) };
                tok = ld_d.1;
                tok = unsafe {
                    store_slot_tok::<BLOCK>(work, linv_off + j * n + j, rows, b0, one / ld_d.0, tok)
                };
                for i in (j + 1i32)..n {
                    let mut sum: Tile<f32, { [BLOCK] }> = zero;
                    for kk in j..i {
                        let ld1: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                            load_slot_tok::<BLOCK>(work, m_off + i * n + kk, rows, b0, tok)
                        };
                        tok = ld1.1;
                        let ld2: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                            load_slot_tok::<BLOCK>(work, linv_off + kk * n + j, rows, b0, tok)
                        };
                        tok = ld2.1;
                        sum = sum - ld1.0 * ld2.0;
                    }
                    let ld_i: (Tile<f32, { [BLOCK] }>, Token) =
                        unsafe { load_slot_tok::<BLOCK>(work, m_off + i * n + i, rows, b0, tok) };
                    tok = ld_i.1;
                    tok = unsafe {
                        store_slot_tok::<BLOCK>(
                            work,
                            linv_off + i * n + j,
                            rows,
                            b0,
                            sum / ld_i.0,
                            tok,
                        )
                    };
                }
            }

            for i in 0i32..n {
                for j in 0i32..n {
                    let start: i32 = if i > j { i } else { j };
                    let mut sum: Tile<f32, { [BLOCK] }> = zero;
                    for kk in start..n {
                        let ld1: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                            load_slot_tok::<BLOCK>(work, linv_off + kk * n + i, rows, b0, tok)
                        };
                        tok = ld1.1;
                        let ld2: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                            load_slot_tok::<BLOCK>(work, linv_off + kk * n + j, rows, b0, tok)
                        };
                        tok = ld2.1;
                        sum = sum + ld1.0 * ld2.0;
                    }
                    tok = unsafe {
                        store_slot_tok::<BLOCK>(work, minv_off + i * n + j, rows, b0, sum, tok)
                    };
                }
            }

            for i in 0i32..n {
                for j in 0i32..n {
                    let mut sum: Tile<f32, { [BLOCK] }> = zero;
                    for kk in 0i32..n {
                        let gr_ik: Tile<f32, { [BLOCK] }> =
                            unsafe { load_row::<BLOCK>(gr, nn, i * n + kk, b0) };
                        let ld_sv: (Tile<f32, { [BLOCK] }>, Token) =
                            unsafe { load_slot_tok::<BLOCK>(work, sv_off + kk, rows, b0, tok) };
                        tok = ld_sv.1;
                        let ld_m: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                            load_slot_tok::<BLOCK>(work, minv_off + kk * n + j, rows, b0, tok)
                        };
                        tok = ld_m.1;
                        sum = sum + gr_ik * ld_sv.0 * ld_m.0;
                    }
                    let ld_svj: (Tile<f32, { [BLOCK] }>, Token) =
                        unsafe { load_slot_tok::<BLOCK>(work, sv_off + j, rows, b0, tok) };
                    tok = ld_svj.1;
                    let mut val: Tile<f32, { [BLOCK] }> = zero - sum * ld_svj.0;
                    if i == j {
                        val = val + one;
                    }
                    tok = unsafe {
                        store_slot_tok::<BLOCK>(work, ainv_off + i * n + j, rows, b0, val, tok)
                    };
                }
            }

            // 4. Per-stream filter + demap -> llr_d
            for st in 0i32..s {
                let mut mu_r: Tile<f32, { [BLOCK] }> = zero;
                let mut mu_i: Tile<f32, { [BLOCK] }> = zero;
                let mut num_r: Tile<f32, { [BLOCK] }> = zero;
                let mut num_i: Tile<f32, { [BLOCK] }> = zero;

                let ld_xr: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work, xre_off + st, rows, b0, tok) };
                tok = ld_xr.1;
                let ld_xi: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work, xim_off + st, rows, b0, tok) };
                tok = ld_xi.1;
                let xs_re: Tile<f32, { [BLOCK] }> = ld_xr.0;
                let xs_im: Tile<f32, { [BLOCK] }> = ld_xi.0;

                for j in 0i32..n {
                    let ld_ar: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                        load_slot_tok::<BLOCK>(work, ainv_off + st * n + j, rows, b0, tok)
                    };
                    tok = ld_ar.1;
                    let ld_ai: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                        load_slot_tok::<BLOCK>(work, ainv_off + (st + s) * n + j, rows, b0, tok)
                    };
                    tok = ld_ai.1;
                    let a_r: Tile<f32, { [BLOCK] }> = ld_ar.0;
                    let a_i: Tile<f32, { [BLOCK] }> = ld_ai.0;

                    let gr_js: Tile<f32, { [BLOCK] }> =
                        unsafe { load_row::<BLOCK>(gr, nn, j * n + st, b0) };
                    let gr_jss: Tile<f32, { [BLOCK] }> =
                        unsafe { load_row::<BLOCK>(gr, nn, j * n + (st + s), b0) };
                    mu_r = mu_r + a_r * gr_js;
                    mu_i = mu_i + a_i * gr_jss;

                    let y_val: Tile<f32, { [BLOCK] }> = if j < s {
                        let idx: i32 = 2i32 * (j * s + st);
                        let g_r: Tile<f32, { [BLOCK] }> =
                            unsafe { load_row::<BLOCK>(g, g_stride, idx, b0) };
                        let g_i: Tile<f32, { [BLOCK] }> =
                            unsafe { load_row::<BLOCK>(g, g_stride, idx + 1i32, b0) };
                        let ym_r: Tile<f32, { [BLOCK] }> =
                            unsafe { load_row::<BLOCK>(y_mf, y_stride, 2i32 * j, b0) };
                        let ld_gx: (Tile<f32, { [BLOCK] }>, Token) =
                            unsafe { load_slot_tok::<BLOCK>(work, gxre_off + j, rows, b0, tok) };
                        tok = ld_gx.1;
                        ym_r + (g_r * xs_re - g_i * xs_im) - ld_gx.0
                    } else {
                        let jj: i32 = j - s;
                        let idx: i32 = 2i32 * (jj * s + st);
                        let g_r: Tile<f32, { [BLOCK] }> =
                            unsafe { load_row::<BLOCK>(g, g_stride, idx, b0) };
                        let g_i: Tile<f32, { [BLOCK] }> =
                            unsafe { load_row::<BLOCK>(g, g_stride, idx + 1i32, b0) };
                        let ym_i: Tile<f32, { [BLOCK] }> =
                            unsafe { load_row::<BLOCK>(y_mf, y_stride, 2i32 * jj + 1i32, b0) };
                        let ld_gx: (Tile<f32, { [BLOCK] }>, Token) =
                            unsafe { load_slot_tok::<BLOCK>(work, gxim_off + jj, rows, b0, tok) };
                        tok = ld_gx.1;
                        ym_i + (g_r * xs_im + g_i * xs_re) - ld_gx.0
                    };
                    num_r = num_r + a_r * y_val;
                    num_i = num_i + a_i * y_val;
                }

                let xh_re: Tile<f32, { [BLOCK] }> = num_r / mu_r;
                let xh_im: Tile<f32, { [BLOCK] }> = num_i / mu_i;
                let ld_vx: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work, vx_off + st, rows, b0, tok) };
                tok = ld_vx.1;
                let var_eff: Tile<f32, { [BLOCK] }> = mu_r / max_tile(one - ld_vx.0 * mu_r, eps_t);
                let inv_no: Tile<f32, { [BLOCK] }> = neg_one * var_eff;

                for pt in 0i32..p {
                    let p_re: Tile<f32, { [BLOCK] }> =
                        unsafe { load_scalar_broadcast::<BLOCK>(points, 2i32 * pt) };
                    let p_im: Tile<f32, { [BLOCK] }> =
                        unsafe { load_scalar_broadcast::<BLOCK>(points, 2i32 * pt + 1i32) };
                    let dr: Tile<f32, { [BLOCK] }> = xh_re - p_re;
                    let di: Tile<f32, { [BLOCK] }> = xh_im - p_im;
                    let mut z: Tile<f32, { [BLOCK] }> = (dr * dr + di * di) * inv_no;
                    for bit in 0i32..num_bits {
                        let shift: i32 = num_bits - 1i32 - bit;
                        let is_one: i32 = (pt >> shift) & 1i32;
                        let ld_l: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                            load_slot_tok::<BLOCK>(
                                work,
                                llr_a_off + st * num_bits + bit,
                                rows,
                                b0,
                                tok,
                            )
                        };
                        tok = ld_l.1;
                        let signed_v: Tile<f32, { [BLOCK] }> = if is_one == 1i32 {
                            ld_l.0
                        } else {
                            zero - ld_l.0
                        };
                        z = z + log_sigmoid_tile::<BLOCK>(signed_v);
                    }
                    tok = unsafe { store_slot_tok::<BLOCK>(work, sl_off + pt, rows, b0, z, tok) };
                }

                for bit in 0i32..num_bits {
                    let shift: i32 = num_bits - 1i32 - bit;
                    let mut z0: Tile<f32, { [BLOCK] }> = neg_inf;
                    let mut z1: Tile<f32, { [BLOCK] }> = neg_inf;
                    for pt in 0i32..p {
                        let ld_z: (Tile<f32, { [BLOCK] }>, Token) =
                            unsafe { load_slot_tok::<BLOCK>(work, sl_off + pt, rows, b0, tok) };
                        let val: Tile<f32, { [BLOCK] }> = ld_z.0;
                        tok = ld_z.1;
                        let is_one: i32 = (pt >> shift) & 1i32;
                        if is_one == 1i32 {
                            z1 = if MAXLOG == 1i32 {
                                max_tile(z1, val)
                            } else {
                                let hi: Tile<f32, { [BLOCK] }> = max_tile(z1, val);
                                let lo: Tile<f32, { [BLOCK] }> = min_tile(z1, val);
                                let is_init: Tile<bool, { [BLOCK] }> = le_tile(z1, init_thresh);
                                select(is_init, val, hi + log(one + exp(lo - hi)))
                            };
                        } else {
                            z0 = if MAXLOG == 1i32 {
                                max_tile(z0, val)
                            } else {
                                let hi: Tile<f32, { [BLOCK] }> = max_tile(z0, val);
                                let lo: Tile<f32, { [BLOCK] }> = min_tile(z0, val);
                                let is_init: Tile<bool, { [BLOCK] }> = le_tile(z0, init_thresh);
                                select(is_init, val, hi + log(one + exp(lo - hi)))
                            };
                        }
                    }
                    tok = unsafe {
                        store_slot_tok::<BLOCK>(
                            work,
                            llr_d_off + st * num_bits + bit,
                            rows,
                            b0,
                            z1 - z0,
                            tok,
                        )
                    };
                }
            }
        }

        for i in 0i32..sk {
            let ld_d: (Tile<f32, { [BLOCK] }>, Token) =
                unsafe { load_slot_tok::<BLOCK>(work, llr_d_off + i, rows, b0, tok) };
            tok = ld_d.1;
            let ld_a: (Tile<f32, { [BLOCK] }>, Token) =
                unsafe { load_slot_tok::<BLOCK>(work, llr_a_off + i, rows, b0, tok) };
            tok = ld_a.1;
            unsafe { store_row::<BLOCK>(out_llr_e, sk, i, b0, ld_d.0 - ld_a.0) };
        }
    }
}

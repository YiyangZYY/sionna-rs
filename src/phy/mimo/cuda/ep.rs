//! Expectation Propagation (EP) MIMO detector as one fused cutile-rs kernel.
//!
//! Matches `../ep.rs` (`ep_loop`). Runs all `num_iter` EP iterations in a single
//! kernel launch per batch, using Cholesky factorisation of `H^T H + 0.5 diag(lam)`
//! in slot-major workspace (`BLOCK` independent MIMO problems in parallel).

#[cutile::module]
pub mod ep_kernel {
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

    #[cutile::entry()]
    pub unsafe fn detect<const BLOCK: i32>(
        out_logits: *mut f32,
        h_t_h: *mut f32,
        h_t_y: *mut f32,
        points: *mut f32,
        work: *mut f32,
        rows: i32,
        encoded_n: i32,
        encoded_p: i32,
        encoded_num_iter: i32,
        beta: f32,
        inv_es: f32,
        prec: f32,
    ) {
        let n: i32 = encoded_n / 2i32;
        let p: i32 = encoded_p / 2i32;
        let num_iter: i32 = encoded_num_iter / 2i32;
        let b0: i32 = get_tile_block_id().0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let half: Tile<f32, { [BLOCK] }> = constant(0.5f32, shape);
        let neg_half: Tile<f32, { [BLOCK] }> = constant(-0.5f32, shape);
        let eps_chol: Tile<f32, { [BLOCK] }> = constant(1.0e-30f32, shape);
        let neg_inf: Tile<f32, { [BLOCK] }> = constant(-1.0e30f32, shape);
        let beta_t: Tile<f32, { [BLOCK] }> = beta.broadcast(shape);
        let one_m_beta: Tile<f32, { [BLOCK] }> = (1.0f32 - beta).broadcast(shape);
        let inv_es_t: Tile<f32, { [BLOCK] }> = inv_es.broadcast(shape);
        let prec_t: Tile<f32, { [BLOCK] }> = prec.broadcast(shape);

        let nn: i32 = n * n;
        let np: i32 = n * p;
        let lam_off: i32 = 0i32;
        let gam_off: i32 = n;
        let a_off: i32 = 2i32 * n;
        let linv_off: i32 = a_off + nn;
        let mu_off: i32 = linv_off + nn;
        let lg_off: i32 = mu_off + n;

        let mut tok: Token = new_token_unordered();
        for i in 0i32..n {
            tok = unsafe { store_slot_tok::<BLOCK>(work, lam_off + i, rows, b0, inv_es_t, tok) };
            tok = unsafe { store_slot_tok::<BLOCK>(work, gam_off + i, rows, b0, zero, tok) };
        }

        for iter in 0i32..num_iter {
            for i in 0i32..n {
                for j in 0i32..n {
                    let mut v: Tile<f32, { [BLOCK] }> =
                        unsafe { load_row::<BLOCK>(h_t_h, nn, i * n + j, b0) };
                    if i == j {
                        let ld: (Tile<f32, { [BLOCK] }>, Token) =
                            unsafe { load_slot_tok::<BLOCK>(work, lam_off + i, rows, b0, tok) };
                        tok = ld.1;
                        v = v + half * ld.0;
                    }
                    tok = unsafe {
                        store_slot_tok::<BLOCK>(work, a_off + i * n + j, rows, b0, v, tok)
                    };
                }
                let hty_i: Tile<f32, { [BLOCK] }> = unsafe { load_row::<BLOCK>(h_t_y, n, i, b0) };
                let ld_g: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work, gam_off + i, rows, b0, tok) };
                tok = ld_g.1;
                tok = unsafe {
                    store_slot_tok::<BLOCK>(work, mu_off + i, rows, b0, hty_i + half * ld_g.0, tok)
                };
            }

            // Cholesky A = L L^T
            for i in 0i32..n {
                for j in 0i32..(i + 1i32) {
                    let ld_s: (Tile<f32, { [BLOCK] }>, Token) =
                        unsafe { load_slot_tok::<BLOCK>(work, a_off + i * n + j, rows, b0, tok) };
                    let mut sum: Tile<f32, { [BLOCK] }> = ld_s.0;
                    tok = ld_s.1;
                    for kk in 0i32..j {
                        let ld1: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                            load_slot_tok::<BLOCK>(work, a_off + i * n + kk, rows, b0, tok)
                        };
                        tok = ld1.1;
                        let ld2: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                            load_slot_tok::<BLOCK>(work, a_off + j * n + kk, rows, b0, tok)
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
                            load_slot_tok::<BLOCK>(work, a_off + j * n + j, rows, b0, tok)
                        };
                        tok = ld_d.1;
                        sum / ld_d.0
                    };
                    tok = unsafe {
                        store_slot_tok::<BLOCK>(work, a_off + i * n + j, rows, b0, out_v, tok)
                    };
                }
            }

            // Forward solve L z = rhs
            for i in 0i32..n {
                let ld_s: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work, mu_off + i, rows, b0, tok) };
                let mut sum: Tile<f32, { [BLOCK] }> = ld_s.0;
                tok = ld_s.1;
                for kk in 0i32..i {
                    let ld1: (Tile<f32, { [BLOCK] }>, Token) =
                        unsafe { load_slot_tok::<BLOCK>(work, a_off + i * n + kk, rows, b0, tok) };
                    tok = ld1.1;
                    let ld2: (Tile<f32, { [BLOCK] }>, Token) =
                        unsafe { load_slot_tok::<BLOCK>(work, mu_off + kk, rows, b0, tok) };
                    tok = ld2.1;
                    sum = sum - ld1.0 * ld2.0;
                }
                let ld_d: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work, a_off + i * n + i, rows, b0, tok) };
                tok = ld_d.1;
                tok = unsafe {
                    store_slot_tok::<BLOCK>(work, mu_off + i, rows, b0, sum / ld_d.0, tok)
                };
            }

            // Backward solve L^T mu = z
            for rev_i in 0i32..n {
                let i: i32 = n - 1i32 - rev_i;
                let ld_s: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work, mu_off + i, rows, b0, tok) };
                let mut sum: Tile<f32, { [BLOCK] }> = ld_s.0;
                tok = ld_s.1;
                for kk in (i + 1i32)..n {
                    let ld1: (Tile<f32, { [BLOCK] }>, Token) =
                        unsafe { load_slot_tok::<BLOCK>(work, a_off + kk * n + i, rows, b0, tok) };
                    tok = ld1.1;
                    let ld2: (Tile<f32, { [BLOCK] }>, Token) =
                        unsafe { load_slot_tok::<BLOCK>(work, mu_off + kk, rows, b0, tok) };
                    tok = ld2.1;
                    sum = sum - ld1.0 * ld2.0;
                }
                let ld_d: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work, a_off + i * n + i, rows, b0, tok) };
                tok = ld_d.1;
                tok = unsafe {
                    store_slot_tok::<BLOCK>(work, mu_off + i, rows, b0, sum / ld_d.0, tok)
                };
            }

            // Invert L into linv_off
            for j in 0i32..n {
                let ld_d: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work, a_off + j * n + j, rows, b0, tok) };
                tok = ld_d.1;
                tok = unsafe {
                    store_slot_tok::<BLOCK>(work, linv_off + j * n + j, rows, b0, one / ld_d.0, tok)
                };
                for i in (j + 1i32)..n {
                    let mut sum: Tile<f32, { [BLOCK] }> = zero;
                    for kk in j..i {
                        let ld1: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                            load_slot_tok::<BLOCK>(work, a_off + i * n + kk, rows, b0, tok)
                        };
                        tok = ld1.1;
                        let ld2: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                            load_slot_tok::<BLOCK>(work, linv_off + kk * n + j, rows, b0, tok)
                        };
                        tok = ld2.1;
                        sum = sum - ld1.0 * ld2.0;
                    }
                    let ld_i: (Tile<f32, { [BLOCK] }>, Token) =
                        unsafe { load_slot_tok::<BLOCK>(work, a_off + i * n + i, rows, b0, tok) };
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

            // Cavity, moments, damped update
            for i in 0i32..n {
                let mut diag_val: Tile<f32, { [BLOCK] }> = zero;
                for j in i..n {
                    let ld_v: (Tile<f32, { [BLOCK] }>, Token) = unsafe {
                        load_slot_tok::<BLOCK>(work, linv_off + j * n + i, rows, b0, tok)
                    };
                    tok = ld_v.1;
                    diag_val = diag_val + ld_v.0 * ld_v.0;
                }
                let sigma_i: Tile<f32, { [BLOCK] }> = half * diag_val;
                let ld_mu: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work, mu_off + i, rows, b0, tok) };
                tok = ld_mu.1;
                let ld_la: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work, lam_off + i, rows, b0, tok) };
                tok = ld_la.1;
                let ld_ga: (Tile<f32, { [BLOCK] }>, Token) =
                    unsafe { load_slot_tok::<BLOCK>(work, gam_off + i, rows, b0, tok) };
                tok = ld_ga.1;

                let mu_i: Tile<f32, { [BLOCK] }> = ld_mu.0;
                let lam_i: Tile<f32, { [BLOCK] }> = ld_la.0;
                let gam_i: Tile<f32, { [BLOCK] }> = ld_ga.0;

                let inv_sig: Tile<f32, { [BLOCK] }> = one / sigma_i;
                let v_obs: Tile<f32, { [BLOCK] }> = max_tile(one / (inv_sig - lam_i), prec_t);
                let x_obs: Tile<f32, { [BLOCK] }> = v_obs * (mu_i * inv_sig - gam_i);

                let inv_2v: Tile<f32, { [BLOCK] }> = neg_half / v_obs;
                let mut max_l: Tile<f32, { [BLOCK] }> = neg_inf;
                for m in 0i32..p {
                    let pt: Tile<f32, { [BLOCK] }> =
                        unsafe { load_scalar_broadcast::<BLOCK>(points, m) };
                    let d: Tile<f32, { [BLOCK] }> = x_obs - pt;
                    let lg: Tile<f32, { [BLOCK] }> = d * d * inv_2v;
                    tok = unsafe { store_slot_tok::<BLOCK>(work, lg_off + m, rows, b0, lg, tok) };
                    max_l = max_tile(max_l, lg);
                    if iter == num_iter - 1i32 {
                        unsafe { store_row::<BLOCK>(out_logits, np, i * p + m, b0, lg) };
                    }
                }

                if iter < num_iter - 1i32 {
                    let mut sum_w: Tile<f32, { [BLOCK] }> = zero;
                    let mut mean: Tile<f32, { [BLOCK] }> = zero;
                    for m in 0i32..p {
                        let ld_l: (Tile<f32, { [BLOCK] }>, Token) =
                            unsafe { load_slot_tok::<BLOCK>(work, lg_off + m, rows, b0, tok) };
                        tok = ld_l.1;
                        let pt: Tile<f32, { [BLOCK] }> =
                            unsafe { load_scalar_broadcast::<BLOCK>(points, m) };
                        let w: Tile<f32, { [BLOCK] }> = exp(ld_l.0 - max_l);
                        sum_w = sum_w + w;
                        mean = mean + w * pt;
                    }
                    mean = mean / sum_w;

                    let mut var_i: Tile<f32, { [BLOCK] }> = zero;
                    for m in 0i32..p {
                        let ld_l: (Tile<f32, { [BLOCK] }>, Token) =
                            unsafe { load_slot_tok::<BLOCK>(work, lg_off + m, rows, b0, tok) };
                        tok = ld_l.1;
                        let pt: Tile<f32, { [BLOCK] }> =
                            unsafe { load_scalar_broadcast::<BLOCK>(points, m) };
                        let w: Tile<f32, { [BLOCK] }> = exp(ld_l.0 - max_l) / sum_w;
                        let d: Tile<f32, { [BLOCK] }> = pt - mean;
                        var_i = var_i + w * d * d;
                    }
                    var_i = max_tile(var_i, prec_t);

                    let lam_prop: Tile<f32, { [BLOCK] }> = one / var_i - one / v_obs;
                    let gam_prop: Tile<f32, { [BLOCK] }> = mean / var_i - x_obs / v_obs;
                    let keep_old: Tile<bool, { [BLOCK] }> = lt_tile(lam_prop, zero);
                    let lam_new: Tile<f32, { [BLOCK] }> = select(keep_old, lam_i, lam_prop);
                    let gam_new: Tile<f32, { [BLOCK] }> = select(keep_old, gam_i, gam_prop);
                    let lam_damp: Tile<f32, { [BLOCK] }> = one_m_beta * lam_new + beta_t * lam_i;
                    let gam_damp: Tile<f32, { [BLOCK] }> = one_m_beta * gam_new + beta_t * gam_i;
                    tok = unsafe {
                        store_slot_tok::<BLOCK>(work, lam_off + i, rows, b0, lam_damp, tok)
                    };
                    tok = unsafe {
                        store_slot_tok::<BLOCK>(work, gam_off + i, rows, b0, gam_damp, tok)
                    };
                }
            }
        }
    }
}

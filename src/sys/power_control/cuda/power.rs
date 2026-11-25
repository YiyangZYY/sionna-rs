//! Fused cutile-rs CUDA kernels for uplink and downlink power control.
//!
//! Matches `../uplink.rs` (`open_loop_uplink_power_control_ut`) and
//! `../downlink.rs` (`downlink_fair_power_control_sample`).
//!
//! Each block handles `BLOCK` elements/batches completely in registers with
//! zero intermediate global memory traffic:
//! - `ul_open_loop_pc`: elementwise open-loop uplink power control.
//! - `dl_fair_pc`: batched alpha-fair downlink power control running the
//!   nested KKT bisection entirely in registers (`FAIRNESS_ZERO == 1` for
//!   closed-form waterfilling, `0` for general `fairness > 0`).

#[cutile::module]
pub mod power_kernel {
    use cutile::core::*;

    /// Loads `base[b0..b0 + BLOCK]` from a 1-D contiguous `f32` buffer.
    unsafe fn load_1d<const BLOCK: i32>(base: *const f32, b0: i32) -> Tile<f32, { [BLOCK] }> {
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

    /// Stores `val` into `base[b0..b0 + BLOCK]` of a 1-D contiguous `f32` buffer.
    unsafe fn store_1d<const BLOCK: i32>(base: *mut f32, b0: i32, val: Tile<f32, { [BLOCK] }>) {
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

    /// Loads column `elem` of a 2-D `[rows, stride]` buffer for rows `b0..b0 + BLOCK`.
    unsafe fn load_row<const BLOCK: i32>(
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

    /// Stores column `elem` of a 2-D `[rows, stride]` buffer for rows `b0..b0 + BLOCK`.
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
                ordering::Weak,
                None::<scope::TileBlock>,
                None,
                None,
                Latency::<0>,
            )
        };
    }

    /// Fused open-loop uplink power control (3GPP TS 38.213 Sec. 7.1.1).
    ///
    /// All buffers are 1-D contiguous `[rows]` `f32` (padded to a multiple of `BLOCK`).
    #[cutile::entry()]
    pub unsafe fn ul_open_loop_pc<const BLOCK: i32>(
        out_tx_power: *mut f32,
        pathloss: *const f32,
        num_rb: *const f32,
        alpha: *const f32,
        p0_dbm: *const f32,
        ut_max_power_dbm: *const f32,
    ) {
        let b0: i32 = get_tile_block_id().0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];

        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let tiny: Tile<f32, { [BLOCK] }> = constant(1.0e-30f32, shape);
        let thirty: Tile<f32, { [BLOCK] }> = constant(30.0f32, shape);
        // 10 / ln(10) and ln(10) / 10
        let c_10_over_ln10: Tile<f32, { [BLOCK] }> = constant(4.3429448f32, shape);
        let c_ln10_over_10: Tile<f32, { [BLOCK] }> = constant(0.23025851f32, shape);

        let pl: Tile<f32, { [BLOCK] }> = unsafe { load_1d::<BLOCK>(pathloss, b0) };
        let rb: Tile<f32, { [BLOCK] }> = unsafe { load_1d::<BLOCK>(num_rb, b0) };
        let a: Tile<f32, { [BLOCK] }> = unsafe { load_1d::<BLOCK>(alpha, b0) };
        let p0: Tile<f32, { [BLOCK] }> = unsafe { load_1d::<BLOCK>(p0_dbm, b0) };
        let pmax: Tile<f32, { [BLOCK] }> = unsafe { load_1d::<BLOCK>(ut_max_power_dbm, b0) };

        let has_rb: Tile<bool, { [BLOCK] }> = lt_tile(zero, rb);
        let pl_db: Tile<f32, { [BLOCK] }> = c_10_over_ln10 * log(max_tile(pl, tiny));
        let rb_db: Tile<f32, { [BLOCK] }> = c_10_over_ln10 * log(max_tile(rb, one));
        let p_dbm: Tile<f32, { [BLOCK] }> = min_tile(p0 + a * pl_db + rb_db, pmax);
        let p_w: Tile<f32, { [BLOCK] }> = exp((p_dbm - thirty) * c_ln10_over_10);
        let tx_p: Tile<f32, { [BLOCK] }> = select(has_rb, p_w, zero);

        unsafe { store_1d::<BLOCK>(out_tx_power, b0, tx_p) };
    }

    /// Evaluates the inner KKT residual `cq * mu_inv - (re * ln(1 + p * cq))^f * (1 + p * cq)`.
    fn kkt_eval<const BLOCK: i32>(
        p: Tile<f32, { [BLOCK] }>,
        cq: Tile<f32, { [BLOCK] }>,
        re: Tile<f32, { [BLOCK] }>,
        mu_inv: Tile<f32, { [BLOCK] }>,
        fairness_t: Tile<f32, { [BLOCK] }>,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let tiny: Tile<f32, { [BLOCK] }> = constant(1.0e-30f32, shape);

        let snr_p1: Tile<f32, { [BLOCK] }> = one + p * cq;
        let rate: Tile<f32, { [BLOCK] }> = re * log(max_tile(snr_p1, one));
        let rate_pos: Tile<bool, { [BLOCK] }> = lt_tile(zero, rate);
        let log_pow: Tile<f32, { [BLOCK] }> =
            select(rate_pos, exp(fairness_t * log(max_tile(rate, tiny))), zero);
        cq * mu_inv - log_pow * snr_p1
    }

    /// Solves the inner KKT equation for a single user across `BLOCK` batches in registers.
    fn solve_user_power<const BLOCK: i32, const FAIRNESS_ZERO: i32>(
        pl: Tile<f32, { [BLOCK] }>,
        ipn: Tile<f32, { [BLOCK] }>,
        re: Tile<f32, { [BLOCK] }>,
        guar_p_per_ut: Tile<f32, { [BLOCK] }>,
        max_p: Tile<f32, { [BLOCK] }>,
        mu_inv: Tile<f32, { [BLOCK] }>,
        fairness_t: Tile<f32, { [BLOCK] }>,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let half: Tile<f32, { [BLOCK] }> = constant(0.5f32, shape);
        let tiny: Tile<f32, { [BLOCK] }> = constant(1.0e-30f32, shape);

        let active: Tile<bool, { [BLOCK] }> = lt_tile(zero, re);
        let re_safe: Tile<f32, { [BLOCK] }> = select(active, re, one);
        let pl_ipn: Tile<f32, { [BLOCK] }> = max_tile(pl * ipn, tiny);
        let cq: Tile<f32, { [BLOCK] }> = one / pl_ipn;
        let p_left: Tile<f32, { [BLOCK] }> = select(active, guar_p_per_ut / re_safe, zero);
        let p_right: Tile<f32, { [BLOCK] }> = select(active, max_p / re_safe, zero);

        let p_star: Tile<f32, { [BLOCK] }> = if FAIRNESS_ZERO == 1i32 {
            max_tile(mu_inv - pl_ipn, p_left)
        } else {
            let kr: Tile<f32, { [BLOCK] }> = kkt_eval::<BLOCK>(p_right, cq, re, mu_inv, fairness_t);
            let kl: Tile<f32, { [BLOCK] }> = kkt_eval::<BLOCK>(p_left, cq, re, mu_inv, fairness_t);
            let mut lo: Tile<f32, { [BLOCK] }> = select(lt_tile(zero, kr), p_right, p_left);
            let mut hi: Tile<f32, { [BLOCK] }> = select(lt_tile(kl, zero), p_left, p_right);
            // 32 bisection steps converge below f32 machine epsilon.
            for _iter in 0i32..32i32 {
                let mid: Tile<f32, { [BLOCK] }> = half * (lo + hi);
                let val: Tile<f32, { [BLOCK] }> =
                    kkt_eval::<BLOCK>(mid, cq, re, mu_inv, fairness_t);
                lo = select(ge_tile(val, zero), mid, lo);
                hi = select(ge_tile(zero, val), mid, hi);
            }
            half * (lo + hi)
        };
        select(active, p_star, zero)
    }

    /// Evaluates outer constraint slackness `max_p - sum_u r_u * p_u*(mu_inv)`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_slack<const BLOCK: i32, const FAIRNESS_ZERO: i32>(
        pathloss: *const f32,
        i_plus_n: *const f32,
        num_re: *const f32,
        num_ut: i32,
        b0: i32,
        guar_p_per_ut: Tile<f32, { [BLOCK] }>,
        max_p: Tile<f32, { [BLOCK] }>,
        mu_inv: Tile<f32, { [BLOCK] }>,
        fairness_t: Tile<f32, { [BLOCK] }>,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let mut total_p: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        for u in 0i32..num_ut {
            let pl: Tile<f32, { [BLOCK] }> = unsafe { load_row::<BLOCK>(pathloss, num_ut, u, b0) };
            let ipn: Tile<f32, { [BLOCK] }> = unsafe { load_row::<BLOCK>(i_plus_n, num_ut, u, b0) };
            let re: Tile<f32, { [BLOCK] }> = unsafe { load_row::<BLOCK>(num_re, num_ut, u, b0) };
            let p_u: Tile<f32, { [BLOCK] }> = solve_user_power::<BLOCK, FAIRNESS_ZERO>(
                pl,
                ipn,
                re,
                guar_p_per_ut,
                max_p,
                mu_inv,
                fairness_t,
            );
            total_p = total_p + re * p_u;
        }
        max_p - total_p
    }

    /// Fused alpha-fair downlink power control (nested KKT bisection in registers).
    ///
    /// - `pathloss`, `i_plus_n`, `num_re`, `out_tx_power`, `out_utility`: `[rows, num_ut]` `f32`
    /// - `bs_max_power_dbm`, `guar_ratio`, `out_mu_inv`: `[rows]` `f32`
    #[cutile::entry()]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dl_fair_pc<const BLOCK: i32, const FAIRNESS_ZERO: i32>(
        out_tx_power: *mut f32,
        out_utility: *mut f32,
        out_mu_inv: *mut f32,
        pathloss: *const f32,
        i_plus_n: *const f32,
        num_re: *const f32,
        bs_max_power_dbm: *const f32,
        guar_ratio: *const f32,
        num_ut: i32,
        fairness: f32,
    ) {
        let b0: i32 = get_tile_block_id().0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];

        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let half: Tile<f32, { [BLOCK] }> = constant(0.5f32, shape);
        let eight: Tile<f32, { [BLOCK] }> = constant(8.0f32, shape);
        let tiny: Tile<f32, { [BLOCK] }> = constant(1.0e-30f32, shape);
        let thirty: Tile<f32, { [BLOCK] }> = constant(30.0f32, shape);
        let c_ln10_over_10: Tile<f32, { [BLOCK] }> = constant(0.23025851f32, shape);
        let fairness_t: Tile<f32, { [BLOCK] }> = fairness.broadcast(shape);

        let pmax_dbm: Tile<f32, { [BLOCK] }> = unsafe { load_1d::<BLOCK>(bs_max_power_dbm, b0) };
        let rho: Tile<f32, { [BLOCK] }> = unsafe { load_1d::<BLOCK>(guar_ratio, b0) };
        let pmax_w: Tile<f32, { [BLOCK] }> = exp((pmax_dbm - thirty) * c_ln10_over_10);

        // Pass 1: total allocated REs and number of scheduled users per batch.
        let mut total_re: Tile<f32, { [BLOCK] }> = zero;
        let mut num_sched: Tile<f32, { [BLOCK] }> = zero;
        for u in 0i32..num_ut {
            let re: Tile<f32, { [BLOCK] }> = unsafe { load_row::<BLOCK>(num_re, num_ut, u, b0) };
            let is_sched: Tile<bool, { [BLOCK] }> = lt_tile(zero, re);
            total_re = total_re + re;
            num_sched = num_sched + select(is_sched, one, zero);
        }

        let has_re: Tile<bool, { [BLOCK] }> = lt_tile(zero, total_re);
        let max_p: Tile<f32, { [BLOCK] }> = select(has_re, pmax_w, zero);
        let sched_safe: Tile<f32, { [BLOCK] }> = max_tile(num_sched, one);
        let guar_p_per_ut: Tile<f32, { [BLOCK] }> = select(has_re, rho * max_p / sched_safe, zero);

        // Outer bracket: [0, 1000] expanded rightward by 8x until slack <= 0.
        let mut mu_left: Tile<f32, { [BLOCK] }> = zero;
        let mut mu_right: Tile<f32, { [BLOCK] }> = constant(1000.0f32, shape);

        for _exp in 0i32..16i32 {
            let s: Tile<f32, { [BLOCK] }> = unsafe {
                eval_slack::<BLOCK, FAIRNESS_ZERO>(
                    pathloss,
                    i_plus_n,
                    num_re,
                    num_ut,
                    b0,
                    guar_p_per_ut,
                    max_p,
                    mu_right,
                    fairness_t,
                )
            };
            let need_expand: Tile<bool, { [BLOCK] }> = lt_tile(zero, s);
            mu_left = select(need_expand, mu_right, mu_left);
            mu_right = select(need_expand, mu_right * eight, mu_right);
        }

        // 40 outer bisection iterations converge below f32 precision.
        for _iter in 0i32..40i32 {
            let mid: Tile<f32, { [BLOCK] }> = half * (mu_left + mu_right);
            let s: Tile<f32, { [BLOCK] }> = unsafe {
                eval_slack::<BLOCK, FAIRNESS_ZERO>(
                    pathloss,
                    i_plus_n,
                    num_re,
                    num_ut,
                    b0,
                    guar_p_per_ut,
                    max_p,
                    mid,
                    fairness_t,
                )
            };
            mu_left = select(ge_tile(s, zero), mid, mu_left);
            mu_right = select(ge_tile(zero, s), mid, mu_right);
        }

        let mu_star: Tile<f32, { [BLOCK] }> = half * (mu_left + mu_right);
        unsafe { store_1d::<BLOCK>(out_mu_inv, b0, mu_star) };

        // Final pass: write tx_power and utility per user.
        for u in 0i32..num_ut {
            let pl: Tile<f32, { [BLOCK] }> = unsafe { load_row::<BLOCK>(pathloss, num_ut, u, b0) };
            let ipn: Tile<f32, { [BLOCK] }> = unsafe { load_row::<BLOCK>(i_plus_n, num_ut, u, b0) };
            let re: Tile<f32, { [BLOCK] }> = unsafe { load_row::<BLOCK>(num_re, num_ut, u, b0) };
            let p_u: Tile<f32, { [BLOCK] }> = solve_user_power::<BLOCK, FAIRNESS_ZERO>(
                pl,
                ipn,
                re,
                guar_p_per_ut,
                max_p,
                mu_star,
                fairness_t,
            );
            let cq: Tile<f32, { [BLOCK] }> = one / max_tile(pl * ipn, tiny);
            let tx_p: Tile<f32, { [BLOCK] }> = p_u * re;
            let util: Tile<f32, { [BLOCK] }> = re * log(max_tile(one + p_u * cq, one));
            unsafe { store_row::<BLOCK>(out_tx_power, num_ut, u, b0, tx_p) };
            unsafe { store_row::<BLOCK>(out_utility, num_ut, u, b0, util) };
        }
    }
}

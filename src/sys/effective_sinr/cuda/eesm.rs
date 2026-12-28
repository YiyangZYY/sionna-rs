//! Exponential Effective SINR Mapping (EESM) as one fused cutile-rs kernel.
//!
//! Matches `../eesm.rs` (`eesm_sample`); Sionna's version is `EESM` in
//! `sionna/sys/effective_sinr.py`.
//!
//! Each kernel block processes one row `b` of `[rows, num_re]` using coalesced
//! `[1, TILE]` vector loads along `num_re`, accumulating `exp(-sinr / beta)`
//! and active counts in registers before a single block-wide `reduce_sum`.

#[cutile::module]
pub mod eesm_kernel {
    use cutile::core::*;

    unsafe fn load_scalar(base: *const f32, idx: i32) -> Tile<f32, { [1] }> {
        let s1: Shape<{ [1] }> = shape![1];
        let p: PointerTile<*const f32, { [] }> = pointer_to_tile(base);
        let p1: PointerTile<*const f32, { [1] }> = p.reshape(s1);
        let ptrs: PointerTile<*const f32, { [1] }> = p1.offset_tile(idx.broadcast(s1));
        let loaded: (Tile<f32, { [1] }>, Token) = unsafe {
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

    unsafe fn store_scalar(base: *mut f32, idx: i32, val: Tile<f32, { [1] }>) {
        let s1: Shape<{ [1] }> = shape![1];
        let p: PointerTile<*mut f32, { [] }> = pointer_to_tile(base);
        let p1: PointerTile<*mut f32, { [1] }> = p.reshape(s1);
        let ptrs: PointerTile<*mut f32, { [1] }> = p1.offset_tile(idx.broadcast(s1));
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

    #[cutile::entry()]
    pub unsafe fn eesm<const TILE: i32>(
        sinr_eff: *mut f32,
        sinr: *const f32,
        beta: *const f32,
        encoded_num_re: i32,
        sinr_eff_min: f32,
        sinr_eff_max: f32,
    ) {
        let num_re: i32 = encoded_num_re / 2i32;
        let b: i32 = get_tile_block_id().0;
        let s1: Shape<{ [1] }> = shape![1];
        let s2: Shape<{ [1, TILE] }> = shape![1, TILE];

        let zero_1: Tile<f32, { [1] }> = constant(0.0f32, s1);
        let one_1: Tile<f32, { [1] }> = constant(1.0f32, s1);
        let lo_1: Tile<f32, { [1] }> = sinr_eff_min.broadcast(s1);
        let hi_1: Tile<f32, { [1] }> = sinr_eff_max.broadcast(s1);

        let zero: Tile<f32, { [1, TILE] }> = constant(0.0f32, s2);
        let one: Tile<f32, { [1, TILE] }> = constant(1.0f32, s2);
        let zero_i: Tile<i32, { [1, TILE] }> = constant(0i32, s2);
        let num_re_t: Tile<i32, { [1, TILE] }> = num_re.broadcast(s2);
        let row_base: Tile<i32, { [1, TILE] }> = (b * num_re).broadcast(s2);

        let beta_1: Tile<f32, { [1] }> = unsafe { load_scalar(beta, b) };
        let beta_t: Tile<f32, { [1, TILE] }> = beta_1.reshape(shape![1, 1]).broadcast(s2);

        let lane: Tile<i32, { [TILE] }> = iota(shape![TILE]);
        let lane_2d: Tile<i32, { [1, TILE] }> = lane.reshape(s2);

        let p_sinr: PointerTile<*const f32, { [] }> = pointer_to_tile(sinr);
        let p_sinr_2d: PointerTile<*const f32, { [1, 1] }> = p_sinr.reshape(shape![1, 1]);
        let ptrs_base: PointerTile<*const f32, { [1, TILE] }> = p_sinr_2d.broadcast(s2);

        let mut sum_exp: Tile<f32, { [1, TILE] }> = zero;
        let mut count: Tile<f32, { [1, TILE] }> = zero;

        let num_tiles: i32 = (num_re + TILE - 1i32) / TILE;
        for t in 0i32..num_tiles {
            let r_idx: Tile<i32, { [1, TILE] }> = lane_2d + (t * TILE).broadcast(s2);
            let in_bounds: Tile<bool, { [1, TILE] }> = lt_tile(r_idx, num_re_t);
            let safe_r: Tile<i32, { [1, TILE] }> = select(in_bounds, r_idx, zero_i);
            let ptrs: PointerTile<*const f32, { [1, TILE] }> =
                ptrs_base.offset_tile(row_base + safe_r);
            let loaded: (Tile<f32, { [1, TILE] }>, Token) = unsafe {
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
            let s: Tile<f32, { [1, TILE] }> = select(in_bounds, loaded.0, zero);
            let active: Tile<bool, { [1, TILE] }> = gt_tile(s, zero);
            let safe_s: Tile<f32, { [1, TILE] }> = select(active, s, zero);
            let term: Tile<f32, { [1, TILE] }> = select(active, exp(zero - safe_s / beta_t), zero);
            sum_exp = sum_exp + term;
            count = count + select(active, one, zero);
        }

        let total_sum: Tile<f32, { [1] }> = reduce_sum(sum_exp, 1i32);
        let total_cnt: Tile<f32, { [1] }> = reduce_sum(count, 1i32);

        let has_active: Tile<bool, { [1] }> = gt_tile(total_cnt, zero_1);
        let safe_cnt: Tile<f32, { [1] }> = max_tile(total_cnt, one_1);
        let mean_exp: Tile<f32, { [1] }> = total_sum / safe_cnt;
        let pos_mean: Tile<bool, { [1] }> = gt_tile(mean_exp, zero_1);
        let safe_mean: Tile<f32, { [1] }> = select(pos_mean, mean_exp, one_1);
        let raw: Tile<f32, { [1] }> = select(pos_mean, zero_1 - beta_1 * log(safe_mean), hi_1);
        let clamped: Tile<f32, { [1] }> = min_tile(max_tile(raw, lo_1), hi_1);
        let out: Tile<f32, { [1] }> = select(has_active, clamped, zero_1);

        unsafe { store_scalar(sinr_eff, b, out) };
    }
}

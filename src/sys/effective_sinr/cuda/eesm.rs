//! Exponential Effective SINR Mapping (EESM) as one fused cutile-rs kernel.
//!
//! Matches `../eesm.rs` (`eesm_sample`); Sionna's version is `EESM` in
//! `sionna/sys/effective_sinr.py`.
//!
//! Each kernel block reduces `BLOCK` independent rows of `[rows, num_re]` in
//! parallel with per-row `beta[b]` and scalar `[sinr_eff_min, sinr_eff_max]`.

#[cutile::module]
pub mod eesm_kernel {
    use cutile::core::*;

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

    unsafe fn load_row_const<const BLOCK: i32>(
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

    #[cutile::entry()]
    pub unsafe fn eesm<const BLOCK: i32>(
        sinr_eff: *mut f32,
        sinr: *const f32,
        beta: *const f32,
        num_re: i32,
        sinr_eff_min: f32,
        sinr_eff_max: f32,
    ) {
        let b0: i32 = get_tile_block_id().0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let lo: Tile<f32, { [BLOCK] }> = sinr_eff_min.broadcast(shape);
        let hi: Tile<f32, { [BLOCK] }> = sinr_eff_max.broadcast(shape);

        let beta_t: Tile<f32, { [BLOCK] }> = unsafe { load_1d::<BLOCK>(beta, b0) };

        let mut sum_exp: Tile<f32, { [BLOCK] }> = zero;
        let mut count: Tile<f32, { [BLOCK] }> = zero;

        for r in 0i32..num_re {
            let s: Tile<f32, { [BLOCK] }> = unsafe { load_row_const::<BLOCK>(sinr, num_re, r, b0) };
            let active: Tile<bool, { [BLOCK] }> = gt_tile(s, zero);
            let safe_s: Tile<f32, { [BLOCK] }> = select(active, s, zero);
            let term: Tile<f32, { [BLOCK] }> = select(active, exp(zero - safe_s / beta_t), zero);
            sum_exp = sum_exp + term;
            count = count + select(active, one, zero);
        }

        let has_active: Tile<bool, { [BLOCK] }> = gt_tile(count, zero);
        let safe_count: Tile<f32, { [BLOCK] }> = max_tile(count, one);
        let mean_exp: Tile<f32, { [BLOCK] }> = sum_exp / safe_count;
        let positive_mean: Tile<bool, { [BLOCK] }> = gt_tile(mean_exp, zero);
        let safe_mean: Tile<f32, { [BLOCK] }> = select(positive_mean, mean_exp, one);
        let raw: Tile<f32, { [BLOCK] }> = select(positive_mean, zero - beta_t * log(safe_mean), hi);
        let clamped: Tile<f32, { [BLOCK] }> = min_tile(max_tile(raw, lo), hi);
        let out: Tile<f32, { [BLOCK] }> = select(has_active, clamped, zero);

        unsafe { store_1d::<BLOCK>(sinr_eff, b0, out) };
    }
}

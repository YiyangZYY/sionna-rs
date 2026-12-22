//! Fused cutile-rs CUDA kernel for open-loop uplink power control.
//!
//! Matches `../uplink.rs` (`open_loop_uplink_power_control_ut`, 3GPP TS 38.213 Sec. 7.1.1).

#[cutile::module]
pub mod uplink_kernel {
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
}

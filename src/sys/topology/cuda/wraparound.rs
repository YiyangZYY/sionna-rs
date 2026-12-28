//! Fused hexagonal-grid wraparound distance as a cutile-rs kernel.
//!
//! Matches `../wraparound.rs` (`hex_wraparound_dist_sample`). Each kernel block
//! handles `BLOCK` UTs in parallel, keeping UT `(x, y)` coordinates in
//! registers while sweeping over all `num_bs` base stations and 7 mirror
//! offsets without materializing an `[num_ut, num_bs, 7, 2]` intermediate.

#[cutile::module]
pub mod wraparound_kernel {
    use cutile::core::*;

    unsafe fn load_f32_indexed<const BLOCK: i32>(
        base: *const f32,
        offs: Tile<i32, { [BLOCK] }>,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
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

    unsafe fn load_scalar_broadcast<const BLOCK: i32>(
        base: *const f32,
        idx: i32,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> = idx.broadcast(shape);
        unsafe { load_f32_indexed::<BLOCK>(base, offs) }
    }

    unsafe fn store_f32_indexed<const BLOCK: i32>(
        base: *mut f32,
        offs: Tile<i32, { [BLOCK] }>,
        val: Tile<f32, { [BLOCK] }>,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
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

    #[cutile::entry()]
    pub unsafe fn hex_wraparound<const BLOCK: i32>(
        out_dist: *mut f32,
        out_pos: *mut f32,
        ut_xy: *const f32,
        bs_xy: *const f32,
        mirror_offsets: *const f32,
        encoded_num_bs: i32,
    ) {
        let num_bs: i32 = encoded_num_bs / 2i32;
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let b0: i32 = block_id.0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];

        let ut_idx: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let two_i: Tile<i32, { [BLOCK] }> = constant(2i32, shape);
        let one_i: Tile<i32, { [BLOCK] }> = constant(1i32, shape);

        // Load this block's UT (x, y) coordinates once into registers.
        let ux: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(ut_xy, ut_idx * two_i) };
        let uy: Tile<f32, { [BLOCK] }> =
            unsafe { load_f32_indexed::<BLOCK>(ut_xy, ut_idx * two_i + one_i) };

        let ox0: Tile<f32, { [BLOCK] }> =
            unsafe { load_scalar_broadcast::<BLOCK>(mirror_offsets, 0i32) };
        let oy0: Tile<f32, { [BLOCK] }> =
            unsafe { load_scalar_broadcast::<BLOCK>(mirror_offsets, 1i32) };

        let num_bs_tile: Tile<i32, { [BLOCK] }> = num_bs.broadcast(shape);
        let ut_bs_base: Tile<i32, { [BLOCK] }> = ut_idx * num_bs_tile;

        for bs in 0i32..num_bs {
            let bx: Tile<f32, { [BLOCK] }> =
                unsafe { load_scalar_broadcast::<BLOCK>(bs_xy, 2i32 * bs) };
            let by: Tile<f32, { [BLOCK] }> =
                unsafe { load_scalar_broadcast::<BLOCK>(bs_xy, 2i32 * bs + 1i32) };

            // Mirror 0 (base grid).
            let mut best_x: Tile<f32, { [BLOCK] }> = bx + ox0;
            let mut best_y: Tile<f32, { [BLOCK] }> = by + oy0;
            let dx0: Tile<f32, { [BLOCK] }> = ux - best_x;
            let dy0: Tile<f32, { [BLOCK] }> = uy - best_y;
            let mut best_d2: Tile<f32, { [BLOCK] }> = dx0 * dx0 + dy0 * dy0;

            // Mirrors 1..7.
            for m in 1i32..7i32 {
                let ox: Tile<f32, { [BLOCK] }> =
                    unsafe { load_scalar_broadcast::<BLOCK>(mirror_offsets, 2i32 * m) };
                let oy: Tile<f32, { [BLOCK] }> =
                    unsafe { load_scalar_broadcast::<BLOCK>(mirror_offsets, 2i32 * m + 1i32) };
                let mx: Tile<f32, { [BLOCK] }> = bx + ox;
                let my: Tile<f32, { [BLOCK] }> = by + oy;
                let dx: Tile<f32, { [BLOCK] }> = ux - mx;
                let dy: Tile<f32, { [BLOCK] }> = uy - my;
                let d2: Tile<f32, { [BLOCK] }> = dx * dx + dy * dy;
                let better: Tile<bool, { [BLOCK] }> = lt_tile(d2, best_d2);
                best_d2 = select(better, d2, best_d2);
                best_x = select(better, mx, best_x);
                best_y = select(better, my, best_y);
            }

            let dist: Tile<f32, { [BLOCK] }> = sqrt(best_d2, rounding::NearestEven, ftz::Disabled);
            let pair_off: Tile<i32, { [BLOCK] }> = ut_bs_base + bs.broadcast(shape);
            unsafe {
                store_f32_indexed::<BLOCK>(out_dist, pair_off, dist);
                store_f32_indexed::<BLOCK>(out_pos, pair_off * two_i, best_x);
                store_f32_indexed::<BLOCK>(out_pos, pair_off * two_i + one_i, best_y);
            }
        }
    }
}

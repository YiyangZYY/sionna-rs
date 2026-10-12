//! Belief-propagation (BP) polar decoding as cutile-rs kernels.
//!
//! The maths and its readable version are in `../bp.rs` and `../boxplus.rs`,
//! which these kernels are tested against; Sionna's version is `PolarBPDecoder`
//! in `sionna/phy/fec/polar/decoding.py`.
//!
//! Each kernel block decodes `BLOCK` codewords in parallel: `init`, then
//! `iter` once per iteration (both right-to-left and left-to-right sweeps in
//! one launch), then `finish`, all queued on PyTorch's stream.
//!
//! Work buffer layout (`(2 * num_stages + 1) * n * rows` floats, codeword-major
//! so each `[BLOCK]` tile is coalesced):
//! - `r`: `[num_stages, n, rows]`, stage `s` at `s * n`;
//! - `l`: `[num_stages + 1, n, rows]`, stage `s` at `s * n` (`l[num_stages]` is `-llr_ch`).

#[cutile::module]
pub mod bp_kernel {
    use cutile::core::*;

    unsafe fn load_frozen<const BLOCK: i32>(base: *const u8, idx: i32) -> Tile<bool, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let p: PointerTile<*const u8, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*const u8, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*const u8, { [BLOCK] }> = p.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = idx.broadcast(shape);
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
        let zero: Tile<u8, { [BLOCK] }> = constant(0u8, shape);
        ne_tile(loaded.0, zero)
    }

    unsafe fn load_slot_mut<const BLOCK: i32>(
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

    unsafe fn load_slot<const BLOCK: i32>(
        base: *const f32,
        slot: i32,
        rows: i32,
        b0: i32,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let offs: Tile<i32, { [BLOCK] }> = iota(shape) + (slot * rows + b0).broadcast(shape);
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
                ordering::Weak,
                None::<scope::TileBlock>,
                None,
                None,
                Latency::<0>,
            )
        };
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
        n: i32,
        b0: i32,
        val: Tile<f32, { [BLOCK] }>,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = b * n.broadcast(shape) + col.broadcast(shape);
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

    /// Initialises `r[0]` from `frozen`, `l[num_stages]` from `-llr`, and zeroes `l[0..num_stages]`.
    #[cutile::entry()]
    pub unsafe fn init<const BLOCK: i32>(
        r: *mut f32,
        l: *mut f32,
        llr: *const f32,
        frozen: *const u8,
        rows: i32,
        n: i32,
        llr_max: f32,
    ) {
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let b0: i32 = block_id.0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let max_tile_v: Tile<f32, { [BLOCK] }> = llr_max.broadcast(shape);

        let mut num_stages: i32 = 0i32;
        let mut m: i32 = 1i32;
        while m < n {
            m = m * 2i32;
            num_stages = num_stages + 1i32;
        }

        for i in 0i32..n {
            let is_frozen: Tile<bool, { [BLOCK] }> = unsafe { load_frozen::<BLOCK>(frozen, i) };
            let r0: Tile<f32, { [BLOCK] }> = select(is_frozen, max_tile_v, zero);
            unsafe { store_slot::<BLOCK>(r, i, rows, b0, r0) };
            let ch: Tile<f32, { [BLOCK] }> = unsafe { load_col::<BLOCK>(llr, i, n, b0) };
            unsafe { store_slot::<BLOCK>(l, num_stages * n + i, rows, b0, zero - ch) };
            for s in 0i32..num_stages {
                unsafe { store_slot::<BLOCK>(l, s * n + i, rows, b0, zero) };
            }
        }
    }

    /// One full BP iteration: right sweep (`0..num_stages-1`), then left sweep (`num_stages-1..=0`).
    #[cutile::entry()]
    pub unsafe fn iter<const BLOCK: i32>(
        r: *mut f32,
        l: *mut f32,
        rows: i32,
        n: i32,
        llr_max: f32,
    ) {
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let b0: i32 = block_id.0 * BLOCK;
        let mut num_stages: i32 = 0i32;
        let mut m: i32 = 1i32;
        while m < n {
            m = m * 2i32;
            num_stages = num_stages + 1i32;
        }
        let half: i32 = n / 2i32;

        // Right messages, from u to the channel.
        for s in 0i32..(num_stages - 1i32) {
            let stride: i32 = 1i32 << s;
            let s_off: i32 = s * n;
            let next_off: i32 = (s + 1i32) * n;
            for k in 0i32..half {
                let i1: i32 = (k / stride) * (2i32 * stride) + (k % stride);
                let i2: i32 = i1 + stride;
                let r1: Tile<f32, { [BLOCK] }> =
                    unsafe { load_slot_mut::<BLOCK>(r, s_off + i1, rows, b0) };
                let r2: Tile<f32, { [BLOCK] }> =
                    unsafe { load_slot_mut::<BLOCK>(r, s_off + i2, rows, b0) };
                let l1: Tile<f32, { [BLOCK] }> =
                    unsafe { load_slot_mut::<BLOCK>(l, next_off + i1, rows, b0) };
                let l2: Tile<f32, { [BLOCK] }> =
                    unsafe { load_slot_mut::<BLOCK>(l, next_off + i2, rows, b0) };
                let r1_out: Tile<f32, { [BLOCK] }> = boxplus::<BLOCK>(r1, l2 + r2, llr_max);
                let r2_out: Tile<f32, { [BLOCK] }> = boxplus::<BLOCK>(r1, l1, llr_max) + r2;
                unsafe { store_slot::<BLOCK>(r, next_off + i1, rows, b0, r1_out) };
                unsafe { store_slot::<BLOCK>(r, next_off + i2, rows, b0, r2_out) };
            }
        }

        // Left messages, from the channel to u.
        for s_rev in 0i32..num_stages {
            let s: i32 = num_stages - 1i32 - s_rev;
            let stride: i32 = 1i32 << s;
            let s_off: i32 = s * n;
            let next_off: i32 = (s + 1i32) * n;
            for k in 0i32..half {
                let i1: i32 = (k / stride) * (2i32 * stride) + (k % stride);
                let i2: i32 = i1 + stride;
                let r1: Tile<f32, { [BLOCK] }> =
                    unsafe { load_slot_mut::<BLOCK>(r, s_off + i1, rows, b0) };
                let r2: Tile<f32, { [BLOCK] }> =
                    unsafe { load_slot_mut::<BLOCK>(r, s_off + i2, rows, b0) };
                let l1: Tile<f32, { [BLOCK] }> =
                    unsafe { load_slot_mut::<BLOCK>(l, next_off + i1, rows, b0) };
                let l2: Tile<f32, { [BLOCK] }> =
                    unsafe { load_slot_mut::<BLOCK>(l, next_off + i2, rows, b0) };
                let l1_out: Tile<f32, { [BLOCK] }> = boxplus::<BLOCK>(l1, l2 + r2, llr_max);
                let l2_out: Tile<f32, { [BLOCK] }> = boxplus::<BLOCK>(r1, l1, llr_max) + l2;
                unsafe { store_slot::<BLOCK>(l, s_off + i1, rows, b0, l1_out) };
                unsafe { store_slot::<BLOCK>(l, s_off + i2, rows, b0, l2_out) };
            }
        }
    }

    /// Writes `-l[0]` (logits) to `u_llr` in batch-major layout.
    #[cutile::entry()]
    pub unsafe fn finish<const BLOCK: i32>(u_llr: *mut f32, l: *const f32, rows: i32, n: i32) {
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let b0: i32 = block_id.0 * BLOCK;
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape![BLOCK]);
        for i in 0i32..n {
            let v: Tile<f32, { [BLOCK] }> = unsafe { load_slot::<BLOCK>(l, i, rows, b0) };
            unsafe { store_col::<BLOCK>(u_llr, i, n, b0, zero - v) };
        }
    }
}

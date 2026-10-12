//! Successive-cancellation (SC) polar decoding as one fused cutile-rs kernel.
//!
//! The maths and its readable version are in `../sc.rs` and `../boxplus.rs`,
//! which this kernel is tested against; Sionna's version is `PolarSCDecoder`
//! in `sionna/phy/fec/polar/decoding.py`.
//!
//! Each kernel block decodes `BLOCK` codewords in parallel, walking the binary
//! tree iteratively leaf by leaf (`phi = 0..n`). Every codeword in the block
//! follows the same schedule, so the whole decode runs in a single launch.
//!
//! Work buffer layout (`4 * n * rows` floats, codeword-major so each `[BLOCK]`
//! tile is coalesced):
//! - `alpha`  at `0`:            `[2 * n, rows]`, stage `s` at slot `1 << s`
//!   (stage `num_stages` at slot `n` holds `-llr_ch`);
//! - `beta_l` at `2 * n * rows`: `[n, rows]`, left-child partial sums, stage `s` at `1 << s`;
//! - `beta_r` at `3 * n * rows`: `[n, rows]`, right-child partial sums, stage `s` at `1 << s`.

#[cutile::module]
pub mod sc_kernel {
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

    /// Stable `x [+] y` on inputs clipped to `+-llr_max`.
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

    /// Decodes `BLOCK` codewords with iterative SC.
    #[cutile::entry()]
    pub unsafe fn decode<const BLOCK: i32>(
        u_hat: *mut f32,
        llr: *const f32,
        frozen: *const u8,
        alpha: *mut f32,
        beta_l: *mut f32,
        beta_r: *mut f32,
        rows: i32,
        n: i32,
        llr_max: f32,
    ) {
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let b0: i32 = block_id.0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let zero: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let one: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let two: Tile<f32, { [BLOCK] }> = constant(2.0f32, shape);

        // num_stages = log2(n).
        let mut num_stages: i32 = 0i32;
        let mut m: i32 = 1i32;
        while m < n {
            m = m * 2i32;
            num_stages = num_stages + 1i32;
        }

        // Load channel LLRs (-logits) into alpha's root stage (slot n..2n).
        for i in 0i32..n {
            let logit: Tile<f32, { [BLOCK] }> = unsafe { load_col::<BLOCK>(llr, i, n, b0) };
            unsafe { store_slot::<BLOCK>(alpha, n + i, rows, b0, zero - logit) };
        }

        for phi in 0i32..n {
            // Walk down to leaf `phi`: one `g` step (for phi > 0) then `f` steps to stage 0.
            let f_top: i32 = if phi > 0i32 {
                let mut tz: i32 = 0i32;
                let mut tmp: i32 = phi;
                while (tmp % 2i32) == 0i32 {
                    tz = tz + 1i32;
                    tmp = tmp / 2i32;
                }
                let half: i32 = 1i32 << tz;
                let parent: i32 = half * 2i32;
                for i in 0i32..half {
                    let a: Tile<f32, { [BLOCK] }> =
                        unsafe { load_slot::<BLOCK>(alpha, parent + i, rows, b0) };
                    let b_val: Tile<f32, { [BLOCK] }> =
                        unsafe { load_slot::<BLOCK>(alpha, parent + half + i, rows, b0) };
                    let bl: Tile<f32, { [BLOCK] }> =
                        unsafe { load_slot::<BLOCK>(beta_l, half + i, rows, b0) };
                    let g: Tile<f32, { [BLOCK] }> = (one - two * bl) * a + b_val;
                    unsafe { store_slot::<BLOCK>(alpha, half + i, rows, b0, g) };
                }
                tz
            } else {
                num_stages
            };

            for s_rev in 0i32..f_top {
                let s: i32 = f_top - s_rev;
                let half: i32 = 1i32 << (s - 1i32);
                let parent: i32 = half * 2i32;
                for i in 0i32..half {
                    let a: Tile<f32, { [BLOCK] }> =
                        unsafe { load_slot::<BLOCK>(alpha, parent + i, rows, b0) };
                    let b_val: Tile<f32, { [BLOCK] }> =
                        unsafe { load_slot::<BLOCK>(alpha, parent + half + i, rows, b0) };
                    let f: Tile<f32, { [BLOCK] }> = boxplus::<BLOCK>(a, b_val, llr_max);
                    unsafe { store_slot::<BLOCK>(alpha, half + i, rows, b0, f) };
                }
            }

            // Leaf decision at stage 0 (slot 1).
            let is_frozen: Tile<bool, { [BLOCK] }> = unsafe { load_frozen::<BLOCK>(frozen, phi) };
            let leaf: Tile<f32, { [BLOCK] }> = unsafe { load_slot::<BLOCK>(alpha, 1i32, rows, b0) };
            let decided: Tile<f32, { [BLOCK] }> = select(le_tile(leaf, zero), one, zero);
            let bit: Tile<f32, { [BLOCK] }> = select(is_frozen, zero, decided);
            unsafe { store_col::<BLOCK>(u_hat, phi, n, b0, bit) };

            // Propagate partial sums upward.
            if (phi % 2i32) == 0i32 {
                unsafe { store_slot::<BLOCK>(beta_l, 1i32, rows, b0, bit) };
            } else {
                unsafe { store_slot::<BLOCK>(beta_r, 1i32, rows, b0, bit) };
                let mut to: i32 = 0i32;
                let mut tmp: i32 = phi;
                while (tmp % 2i32) == 1i32 {
                    to = to + 1i32;
                    tmp = tmp / 2i32;
                }
                let steps: i32 = if to < num_stages {
                    to
                } else {
                    num_stages - 1i32
                };
                for st in 0i32..steps {
                    let half: i32 = 1i32 << st;
                    let parent: i32 = half * 2i32;
                    let to_right: bool = ((phi / parent) % 2i32) == 1i32;
                    for i in 0i32..half {
                        let bl: Tile<f32, { [BLOCK] }> =
                            unsafe { load_slot::<BLOCK>(beta_l, half + i, rows, b0) };
                        let br: Tile<f32, { [BLOCK] }> =
                            unsafe { load_slot::<BLOCK>(beta_r, half + i, rows, b0) };
                        let xor_val: Tile<f32, { [BLOCK] }> = absf(bl - br);
                        if to_right {
                            unsafe { store_slot::<BLOCK>(beta_r, parent + i, rows, b0, xor_val) };
                            unsafe { store_slot::<BLOCK>(beta_r, parent + half + i, rows, b0, br) };
                        } else {
                            unsafe { store_slot::<BLOCK>(beta_l, parent + i, rows, b0, xor_val) };
                            unsafe { store_slot::<BLOCK>(beta_l, parent + half + i, rows, b0, br) };
                        }
                    }
                }
            }
        }
    }
}

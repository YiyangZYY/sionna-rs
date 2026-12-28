//! Rate-1/n convolutional encoding as one fused cutile-rs kernel.
//!
//! The maths and its readable version are in `../trellis.rs`, which this
//! kernel is tested against; Sionna's version is `ConvEncoder` in
//! `sionna/phy/fec/conv/encoding.py`.
//!
//! Each kernel block encodes `BLOCK` codewords in parallel, walking the
//! trellis one input symbol at a time (`t = 0..num_syms`).

#[cutile::module]
pub mod encode_kernel {
    use cutile::core::*;

    unsafe fn load_col<const BLOCK: i32>(
        base: *const f32,
        col: i32,
        stride: i32,
        b0: i32,
    ) -> Tile<f32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = b * stride.broadcast(shape) + col.broadcast(shape);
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
        stride: i32,
        b0: i32,
        val: Tile<f32, { [BLOCK] }>,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b: Tile<i32, { [BLOCK] }> = iota(shape) + b0.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = b * stride.broadcast(shape) + col.broadcast(shape);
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

    unsafe fn gather_i32<const BLOCK: i32>(
        base: *const i32,
        idx: Tile<i32, { [BLOCK] }>,
    ) -> Tile<i32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let p: PointerTile<*const i32, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*const i32, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*const i32, { [BLOCK] }> = p.broadcast(shape);
        let ptrs: PointerTile<*const i32, { [BLOCK] }> = ptrs.offset_tile(idx);
        let loaded: (Tile<i32, { [BLOCK] }>, Token) = unsafe {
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

    /// Encodes `BLOCK` codewords of `k` information bits plus `num_syms - k`
    /// terminating steps into `[rows, num_syms * conv_n]`.
    #[cutile::entry()]
    pub unsafe fn encode<const BLOCK: i32>(
        cw: *mut f32,
        bits: *const f32,
        to_nodes: *const i32,
        op_by_fromnode: *const i32,
        rows: i32,
        encoded_k: i32,
        encoded_num_syms: i32,
        encoded_ns: i32,
        encoded_conv_n: i32,
    ) {
        let k: i32 = encoded_k / 2i32;
        let num_syms: i32 = encoded_num_syms / 2i32;
        let ns: i32 = encoded_ns / 2i32;
        let conv_n: i32 = encoded_conv_n / 2i32;
        let _ = rows;
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let b0: i32 = block_id.0 * BLOCK;
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let f0: Tile<f32, { [BLOCK] }> = constant(0.0f32, shape);
        let f1: Tile<f32, { [BLOCK] }> = constant(1.0f32, shape);
        let half: Tile<f32, { [BLOCK] }> = constant(0.5f32, shape);
        let i0: Tile<i32, { [BLOCK] }> = constant(0i32, shape);
        let i1: Tile<i32, { [BLOCK] }> = constant(1i32, shape);
        let i2: Tile<i32, { [BLOCK] }> = constant(2i32, shape);
        let half_ns: Tile<i32, { [BLOCK] }> = (ns / 2i32).broadcast(shape);
        let cw_stride: i32 = num_syms * conv_n;

        let mut state: Tile<i32, { [BLOCK] }> = constant(0i32, shape);

        for t in 0i32..num_syms {
            let u: Tile<i32, { [BLOCK] }> = if t < k {
                let bit: Tile<f32, { [BLOCK] }> = unsafe { load_col::<BLOCK>(bits, t, k, b0) };
                select(gt_tile(bit, half), i1, i0)
            } else {
                let to0: Tile<i32, { [BLOCK] }> =
                    unsafe { gather_i32::<BLOCK>(to_nodes, state * i2) };
                select(ge_tile(to0, half_ns), i1, i0)
            };

            let idx: Tile<i32, { [BLOCK] }> = state * i2 + u;
            let sym: Tile<i32, { [BLOCK] }> = unsafe { gather_i32::<BLOCK>(op_by_fromnode, idx) };
            let next_state: Tile<i32, { [BLOCK] }> = unsafe { gather_i32::<BLOCK>(to_nodes, idx) };

            for j in 0i32..conv_n {
                let p2: i32 = 1i32 << (conv_n - 1i32 - j);
                let q: Tile<i32, { [BLOCK] }> = sym / p2.broadcast(shape);
                let bit_i: Tile<i32, { [BLOCK] }> = q - (q / i2) * i2;
                let bit_f: Tile<f32, { [BLOCK] }> = select(eq_tile(bit_i, i1), f1, f0);
                unsafe { store_col::<BLOCK>(cw, t * conv_n + j, cw_stride, b0, bit_f) };
            }
            state = next_state;
        }
    }
}

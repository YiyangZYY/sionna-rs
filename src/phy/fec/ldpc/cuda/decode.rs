//! Flooding belief propagation as cutile-rs kernels, one launch per half
//! iteration.
//!
//! The maths and its readable version are in `../decode.rs` and
//! `../check_node.rs`, which these kernels are tested against; Sionna's
//! version is `LDPCBPDecoder` in `sionna/phy/fec/ldpc/decoding.py`.
//!
//! Every check node needs every variable node's messages from the step before,
//! so the two halves of an iteration are separate launches: the stream orders
//! them, with no grid-wide synchronisation inside a kernel. A launch handles one
//! node per kernel block in grid x, and `BLOCK` codewords in grid y; its tile
//! is `[BLOCK, D]`, one value per (codeword, edge of the node).
//!
//! Conventions:
//! - the graph arrives as two tables, `cn_edges` `[num_cns, DC]` and
//!   `vn_edges` `[num_vns, DV]`: each node's edge indices, padded with -1. `DC`
//!   and `DV` are powers of two (every tile dimension must be), so a node
//!   gathers its edges with a mask and no loop.
//! - the messages live in the caller's work buffer, edge-major: message `e` of
//!   codeword `b` sits at `e * rows + b`, so a node's `BLOCK` codewords read
//!   consecutive addresses for each of its edges.
//! - `start` reads, and `finish` writes, the batch-major layout of `../ops.rs`,
//!   whose rows are `vn_stride` and `edge_stride` long.
//! - the messages are LLRs, ln(Pr(0) / Pr(1)); the inputs and outputs logits,
//!   so the sign flips in `start` and `finish`, as in the reference.
//! - every message is clipped to +-`llr_max` (infinity for no clipping).
//! - the check-node rule is the generic `RULE` (0 boxplus-phi, 1 boxplus,
//!   2 min-sum, 3 offset min-sum), so each rule compiles to its own kernel.
//! - single precision, with the numerical guards of Sionna's float32 path
//!   (`phi`'s bounds), where the reference uses the float64 ones.

#[cutile::module]
pub mod decode_kernel {
    use cutile::core::*;

    // -----------------------------------------------------------------------
    // Gathering a node's messages

    /// Row `node` of an edge table: the node's `D` edge indices, -1 past its
    /// degree.
    unsafe fn node_edges<const D: i32>(table: *const i32, node: i32) -> Tile<i32, { [D] }> {
        let row: Shape<{ [D] }> = shape![D];
        let first: i32 = node * D;
        let cols: Tile<i32, { [D] }> = iota(row) + first.broadcast(row);
        let base: PointerTile<*const i32, { [] }> = pointer_to_tile(table);
        let base: PointerTile<*const i32, { [1] }> = base.reshape(shape![1]);
        let ptrs: PointerTile<*const i32, { [D] }> = base.broadcast(row);
        let ptrs: PointerTile<*const i32, { [D] }> = ptrs.offset_tile(cols);
        // SAFETY: the caller passes a table with this row.
        let loaded: (Tile<i32, { [D] }>, Token) = unsafe {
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

    /// The offsets `b * row_step + e * col_step` of every (codeword `b`, edge
    /// `e`) in the tile, for codewords `b0..b0 + BLOCK`.
    fn offsets<const BLOCK: i32, const D: i32>(
        edges: Tile<i32, { [D] }>,
        col_step: i32,
        b0: i32,
        row_step: i32,
    ) -> Tile<i32, { [BLOCK, D] }> {
        let tile: Shape<{ [BLOCK, D] }> = shape![BLOCK, D];
        let per_row: Shape<{ [BLOCK] }> = shape![BLOCK];
        let b: Tile<i32, { [BLOCK] }> = iota(per_row) + b0.broadcast(per_row);
        let b: Tile<i32, { [BLOCK] }> = b * row_step.broadcast(per_row);
        let b: Tile<i32, { [BLOCK, D] }> = b.reshape(shape![BLOCK, 1]).broadcast(tile);
        // Padding edges (-1) point at edge 0; the callers' masks hide them.
        let none: Tile<i32, { [D] }> = constant(0i32, shape![D]);
        let e: Tile<i32, { [D] }> = max_tile(edges, none);
        let e: Tile<i32, { [D] }> = e * col_step.broadcast(shape![D]);
        let e: Tile<i32, { [BLOCK, D] }> = e.reshape(shape![1, D]).broadcast(tile);
        b + e
    }

    /// `base[offsets]` where `valid`, 0 elsewhere.
    unsafe fn gather<const BLOCK: i32, const D: i32>(
        base: *const f32,
        offsets: Tile<i32, { [BLOCK, D] }>,
        valid: Tile<bool, { [BLOCK, D] }>,
    ) -> Tile<f32, { [BLOCK, D] }> {
        let tile: Shape<{ [BLOCK, D] }> = shape![BLOCK, D];
        let ptr: PointerTile<*const f32, { [] }> = pointer_to_tile(base);
        let ptr: PointerTile<*const f32, { [1, 1] }> = ptr.reshape(shape![1, 1]);
        let ptrs: PointerTile<*const f32, { [BLOCK, D] }> = ptr.broadcast(tile);
        let ptrs: PointerTile<*const f32, { [BLOCK, D] }> = ptrs.offset_tile(offsets);
        // SAFETY: the caller passes offsets inside the buffer where `valid`.
        let loaded: (Tile<f32, { [BLOCK, D] }>, Token) = unsafe {
            load_ptr_tko(
                ptrs,
                ordering::Weak,
                None::<scope::TileBlock>,
                Some(valid),
                Some(0.0f32),
                None,
                Latency::<0>,
            )
        };
        loaded.0
    }

    /// `base[offsets] = x` where `valid`.
    unsafe fn scatter<const BLOCK: i32, const D: i32>(
        base: *mut f32,
        offsets: Tile<i32, { [BLOCK, D] }>,
        x: Tile<f32, { [BLOCK, D] }>,
        valid: Tile<bool, { [BLOCK, D] }>,
    ) {
        let tile: Shape<{ [BLOCK, D] }> = shape![BLOCK, D];
        let ptr: PointerTile<*mut f32, { [] }> = pointer_to_tile(base);
        let ptr: PointerTile<*mut f32, { [1, 1] }> = ptr.reshape(shape![1, 1]);
        let ptrs: PointerTile<*mut f32, { [BLOCK, D] }> = ptr.broadcast(tile);
        let ptrs: PointerTile<*mut f32, { [BLOCK, D] }> = ptrs.offset_tile(offsets);
        // SAFETY: as in `gather`; no two lanes of a launch write one address,
        // since every edge belongs to one node of each kind.
        unsafe {
            store_ptr_tko(
                ptrs,
                x,
                ordering::Weak,
                None::<scope::TileBlock>,
                Some(valid),
                None,
                Latency::<0>,
            )
        };
    }

    /// The tile summed over a node's edges, spread back over them.
    fn sum_edges<const BLOCK: i32, const D: i32>(
        x: Tile<f32, { [BLOCK, D] }>,
    ) -> Tile<f32, { [BLOCK, D] }> {
        let total: Tile<f32, { [BLOCK] }> = reduce_sum(x, 1i32);
        total.reshape(shape![BLOCK, 1]).broadcast(shape![BLOCK, D])
    }

    fn clip<const BLOCK: i32, const D: i32>(
        x: Tile<f32, { [BLOCK, D] }>,
        llr_max: f32,
    ) -> Tile<f32, { [BLOCK, D] }> {
        let tile: Shape<{ [BLOCK, D] }> = shape![BLOCK, D];
        let hi: Tile<f32, { [BLOCK, D] }> = llr_max.broadcast(tile);
        let lo: Tile<f32, { [BLOCK, D] }> = constant(0.0f32, tile) - hi;
        min_tile(max_tile(x, lo), hi)
    }

    // -----------------------------------------------------------------------
    // Check-node rules (`../check_node.rs`)

    /// Each edge's extrinsic sign: the product of every message's sign times
    /// its own (zero counts as positive). Padding lanes hold 0, so they count
    /// as positive and change nothing.
    fn signs<const BLOCK: i32, const D: i32>(
        x: Tile<f32, { [BLOCK, D] }>,
    ) -> Tile<f32, { [BLOCK, D] }> {
        let tile: Shape<{ [BLOCK, D] }> = shape![BLOCK, D];
        let zero: Tile<f32, { [BLOCK, D] }> = constant(0.0f32, tile);
        let one: Tile<f32, { [BLOCK, D] }> = constant(1.0f32, tile);
        let own: Tile<f32, { [BLOCK, D] }> = select(lt_tile(x, zero), zero - one, one);
        let all: Tile<f32, { [BLOCK] }> = reduce_prod(own, 1i32);
        let all: Tile<f32, { [BLOCK, D] }> = all.reshape(shape![BLOCK, 1]).broadcast(tile);
        all * own
    }

    /// phi(x) = -ln tanh(x/2), with the argument clamped to Sionna's float32
    /// bounds.
    fn phi<const BLOCK: i32, const D: i32>(
        x: Tile<f32, { [BLOCK, D] }>,
    ) -> Tile<f32, { [BLOCK, D] }> {
        let tile: Shape<{ [BLOCK, D] }> = shape![BLOCK, D];
        let lo: Tile<f32, { [BLOCK, D] }> = constant(8.5e-8f32, tile);
        let hi: Tile<f32, { [BLOCK, D] }> = constant(16.635532f32, tile);
        let one: Tile<f32, { [BLOCK, D] }> = constant(1.0f32, tile);
        let e: Tile<f32, { [BLOCK, D] }> = exp(min_tile(max_tile(x, lo), hi));
        log(e + one) - log(e - one)
    }

    fn boxplus_phi<const BLOCK: i32, const D: i32>(
        x: Tile<f32, { [BLOCK, D] }>,
        valid: Tile<bool, { [BLOCK, D] }>,
    ) -> Tile<f32, { [BLOCK, D] }> {
        let zero: Tile<f32, { [BLOCK, D] }> = constant(0.0f32, shape![BLOCK, D]);
        let p: Tile<f32, { [BLOCK, D] }> = select(valid, phi(absf(x)), zero);
        signs(x) * phi(sum_edges(p) - p)
    }

    fn boxplus<const BLOCK: i32, const D: i32>(
        x: Tile<f32, { [BLOCK, D] }>,
        valid: Tile<bool, { [BLOCK, D] }>,
    ) -> Tile<f32, { [BLOCK, D] }> {
        let tile: Shape<{ [BLOCK, D] }> = shape![BLOCK, D];
        let zero: Tile<f32, { [BLOCK, D] }> = constant(0.0f32, tile);
        let one: Tile<f32, { [BLOCK, D] }> = constant(1.0f32, tile);
        let half: Tile<f32, { [BLOCK, D] }> = constant(0.5f32, tile);
        let tiny: Tile<f32, { [BLOCK, D] }> = constant(1e-12f32, tile);
        // tanh(x/2), never exactly 0, and 1 on padding lanes so that they leave
        // the product alone.
        let t: Tile<f32, { [BLOCK, D] }> = tanh(x * half);
        let t: Tile<f32, { [BLOCK, D] }> = select(eq_tile(t, zero), tiny, t);
        let t: Tile<f32, { [BLOCK, D] }> = select(valid, t, one);
        let product: Tile<f32, { [BLOCK] }> = reduce_prod(t, 1i32);
        let product: Tile<f32, { [BLOCK, D] }> = product.reshape(shape![BLOCK, 1]).broadcast(tile);
        let e: Tile<f32, { [BLOCK, D] }> = (one / t) * product;
        let small: Tile<f32, { [BLOCK, D] }> = constant(1e-7f32, tile);
        let e: Tile<f32, { [BLOCK, D] }> = select(lt_tile(absf(e), small), zero, e);
        let limit: Tile<f32, { [BLOCK, D] }> = one - small;
        let e: Tile<f32, { [BLOCK, D] }> = min_tile(max_tile(e, zero - limit), limit);
        // 2 atanh(e)
        log((one + e) / (one - e))
    }

    fn min_sum<const BLOCK: i32, const D: i32>(
        x: Tile<f32, { [BLOCK, D] }>,
        valid: Tile<bool, { [BLOCK, D] }>,
        offset: f32,
    ) -> Tile<f32, { [BLOCK, D] }> {
        let tile: Shape<{ [BLOCK, D] }> = shape![BLOCK, D];
        let zero: Tile<f32, { [BLOCK, D] }> = constant(0.0f32, tile);
        let one: Tile<f32, { [BLOCK, D] }> = constant(1.0f32, tile);
        let huge: Tile<f32, { [BLOCK, D] }> = constant(1.0e30f32, tile);
        let no_message: Tile<f32, { [BLOCK, D] }> = constant(1.0e6f32, tile);

        let a: Tile<f32, { [BLOCK, D] }> = select(valid, absf(x), huge);
        let smallest: Tile<f32, { [BLOCK] }> = reduce_min(a, 1i32);
        let smallest: Tile<f32, { [BLOCK, D] }> =
            smallest.reshape(shape![BLOCK, 1]).broadcast(tile);
        let is_min: Tile<bool, { [BLOCK, D] }> = eq_tile(a, smallest);
        let holders: Tile<f32, { [BLOCK, D] }> = sum_edges(select(is_min, one, zero));
        // The second smallest, as a distance above the smallest (see the
        // reference); padding lanes count as no message.
        let d: Tile<f32, { [BLOCK, D] }> = select(valid, a - smallest, zero);
        let d: Tile<f32, { [BLOCK, D] }> = select(eq_tile(d, zero), no_message, d);
        let above: Tile<f32, { [BLOCK] }> = reduce_min(d, 1i32);
        let above: Tile<f32, { [BLOCK, D] }> = above.reshape(shape![BLOCK, 1]).broadcast(tile);
        let second: Tile<f32, { [BLOCK, D] }> = above + smallest;

        let only_holder: Tile<bool, { [BLOCK, D] }> = eq_tile(holders, one);
        let others: Tile<f32, { [BLOCK, D] }> =
            select(is_min, select(only_holder, second, smallest), smallest);
        let shifted: Tile<f32, { [BLOCK, D] }> = others - offset.broadcast(tile);
        signs(x) * max_tile(shifted, zero)
    }

    // -----------------------------------------------------------------------
    // The kernels

    /// Which lanes of the tile hold a real edge: the table pads with -1.
    fn edge_mask<const BLOCK: i32, const D: i32>(
        edges: Tile<i32, { [D] }>,
    ) -> Tile<bool, { [BLOCK, D] }> {
        let zero: Tile<i32, { [D] }> = constant(0i32, shape![D]);
        let real: Tile<bool, { [D] }> = ge_tile(edges, zero);
        real.reshape(shape![1, D]).broadcast(shape![BLOCK, D])
    }

    /// Before the first iteration, for each variable node: its channel LLR
    /// (clipped, sign flipped), the v2c messages to start from, and c2v
    /// messages of 0, so that `finish` after no iteration gives the channel.
    #[cutile::entry()]
    pub unsafe fn start<const BLOCK: i32, const DV: i32, const RESUME: i32>(
        v2c: *mut f32,
        c2v: *mut f32,
        llr_vn: *mut f32,
        llr: *const f32,
        state: *const f32,
        vn_edges: *const i32,
        rows: i32,
        vn_stride: i32,
        edge_stride: i32,
        llr_max: f32,
    ) {
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let v: i32 = block_id.0;
        let b0: i32 = block_id.1 * BLOCK;
        let tile: Shape<{ [BLOCK, DV] }> = shape![BLOCK, DV];
        let column: Shape<{ [BLOCK, 1] }> = shape![BLOCK, 1];
        let all: Tile<bool, { [BLOCK, 1] }> = constant(true, column);

        // The channel logits of this node, one per codeword.
        let this: Tile<i32, { [1] }> = v.broadcast(shape![1]);
        let at: Tile<i32, { [BLOCK, 1] }> = offsets::<BLOCK, 1>(this, 1i32, b0, vn_stride);
        let logit: Tile<f32, { [BLOCK, 1] }> = unsafe { gather::<BLOCK, 1>(llr, at, all) };
        let zero: Tile<f32, { [BLOCK, 1] }> = constant(0.0f32, column);
        let l: Tile<f32, { [BLOCK, 1] }> = zero - clip(logit, llr_max);
        let at: Tile<i32, { [BLOCK, 1] }> = offsets::<BLOCK, 1>(this, rows, b0, 1i32);
        unsafe { scatter::<BLOCK, 1>(llr_vn, at, l, all) };

        let edges: Tile<i32, { [DV] }> = unsafe { node_edges::<DV>(vn_edges, v) };
        let valid: Tile<bool, { [BLOCK, DV] }> = edge_mask::<BLOCK, DV>(edges);
        let at: Tile<i32, { [BLOCK, DV] }> = offsets::<BLOCK, DV>(edges, rows, b0, 1i32);
        let zeros: Tile<f32, { [BLOCK, DV] }> = constant(0.0f32, tile);
        let first: Tile<f32, { [BLOCK, DV] }> = if RESUME == 1i32 {
            let at_state: Tile<i32, { [BLOCK, DV] }> =
                offsets::<BLOCK, DV>(edges, 1i32, b0, edge_stride);
            zeros - unsafe { gather::<BLOCK, DV>(state, at_state, valid) }
        } else {
            l.broadcast(tile)
        };
        unsafe { scatter::<BLOCK, DV>(v2c, at, first, valid) };
        unsafe { scatter::<BLOCK, DV>(c2v, at, zeros, valid) };
    }

    /// Half an iteration: every check node's messages to its variable nodes.
    #[cutile::entry()]
    pub unsafe fn check<const BLOCK: i32, const DC: i32, const RULE: i32>(
        c2v: *mut f32,
        v2c: *const f32,
        cn_edges: *const i32,
        rows: i32,
        llr_max: f32,
    ) {
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let c: i32 = block_id.0;
        let b0: i32 = block_id.1 * BLOCK;
        let edges: Tile<i32, { [DC] }> = unsafe { node_edges::<DC>(cn_edges, c) };
        let valid: Tile<bool, { [BLOCK, DC] }> = edge_mask::<BLOCK, DC>(edges);
        let at: Tile<i32, { [BLOCK, DC] }> = offsets::<BLOCK, DC>(edges, rows, b0, 1i32);
        let x: Tile<f32, { [BLOCK, DC] }> = unsafe { gather::<BLOCK, DC>(v2c, at, valid) };
        let y: Tile<f32, { [BLOCK, DC] }> = if RULE == 0i32 {
            boxplus_phi(x, valid)
        } else if RULE == 1i32 {
            boxplus(x, valid)
        } else if RULE == 2i32 {
            min_sum(x, valid, 0.0f32)
        } else {
            min_sum(x, valid, 0.5f32)
        };
        unsafe { scatter::<BLOCK, DC>(c2v, at, clip(y, llr_max), valid) };
    }

    /// The other half: every variable node's total, and its extrinsic messages
    /// back to its check nodes.
    #[cutile::entry()]
    pub unsafe fn variable<const BLOCK: i32, const DV: i32>(
        v2c: *mut f32,
        c2v: *const f32,
        llr_vn: *const f32,
        vn_edges: *const i32,
        rows: i32,
        llr_max: f32,
    ) {
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let v: i32 = block_id.0;
        let b0: i32 = block_id.1 * BLOCK;
        let total: Tile<f32, { [BLOCK, DV] }> =
            unsafe { vn_total::<BLOCK, DV>(c2v, llr_vn, vn_edges, rows, v, b0) };
        let edges: Tile<i32, { [DV] }> = unsafe { node_edges::<DV>(vn_edges, v) };
        let valid: Tile<bool, { [BLOCK, DV] }> = edge_mask::<BLOCK, DV>(edges);
        let at: Tile<i32, { [BLOCK, DV] }> = offsets::<BLOCK, DV>(edges, rows, b0, 1i32);
        let m: Tile<f32, { [BLOCK, DV] }> = unsafe { gather::<BLOCK, DV>(c2v, at, valid) };
        unsafe { scatter::<BLOCK, DV>(v2c, at, clip(total - m, llr_max), valid) };
    }

    /// L + the sum of a variable node's incoming c2v messages, spread over its
    /// edges.
    unsafe fn vn_total<const BLOCK: i32, const DV: i32>(
        c2v: *const f32,
        llr_vn: *const f32,
        vn_edges: *const i32,
        rows: i32,
        v: i32,
        b0: i32,
    ) -> Tile<f32, { [BLOCK, DV] }> {
        let tile: Shape<{ [BLOCK, DV] }> = shape![BLOCK, DV];
        let edges: Tile<i32, { [DV] }> = unsafe { node_edges::<DV>(vn_edges, v) };
        let valid: Tile<bool, { [BLOCK, DV] }> = edge_mask::<BLOCK, DV>(edges);
        let at: Tile<i32, { [BLOCK, DV] }> = offsets::<BLOCK, DV>(edges, rows, b0, 1i32);
        let m: Tile<f32, { [BLOCK, DV] }> = unsafe { gather::<BLOCK, DV>(c2v, at, valid) };
        let this: Tile<i32, { [1] }> = v.broadcast(shape![1]);
        let at_l: Tile<i32, { [BLOCK, 1] }> = offsets::<BLOCK, 1>(this, rows, b0, 1i32);
        let all: Tile<bool, { [BLOCK, 1] }> = constant(true, shape![BLOCK, 1]);
        let l: Tile<f32, { [BLOCK, 1] }> = unsafe { gather::<BLOCK, 1>(llr_vn, at_l, all) };
        sum_edges(m) + l.broadcast(tile)
    }

    /// After the last iteration: the output logits and the state, in the
    /// batch-major layout.
    #[cutile::entry()]
    pub unsafe fn finish<const BLOCK: i32, const DV: i32>(
        x_hat: *mut f32,
        state_out: *mut f32,
        v2c: *const f32,
        c2v: *const f32,
        llr_vn: *const f32,
        vn_edges: *const i32,
        rows: i32,
        vn_stride: i32,
        edge_stride: i32,
        llr_max: f32,
    ) {
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let v: i32 = block_id.0;
        let b0: i32 = block_id.1 * BLOCK;
        let column: Shape<{ [BLOCK, 1] }> = shape![BLOCK, 1];

        // Every lane of the total holds the same value; keep the first.
        let total: Tile<f32, { [BLOCK, DV] }> =
            unsafe { vn_total::<BLOCK, DV>(c2v, llr_vn, vn_edges, rows, v, b0) };
        let total: Tile<f32, { [BLOCK] }> = reduce_max(total, 1i32);
        let total: Tile<f32, { [BLOCK, 1] }> = total.reshape(column);
        let zero: Tile<f32, { [BLOCK, 1] }> = constant(0.0f32, column);
        let this: Tile<i32, { [1] }> = v.broadcast(shape![1]);
        let at: Tile<i32, { [BLOCK, 1] }> = offsets::<BLOCK, 1>(this, 1i32, b0, vn_stride);
        let all: Tile<bool, { [BLOCK, 1] }> = constant(true, column);
        unsafe { scatter::<BLOCK, 1>(x_hat, at, zero - clip(total, llr_max), all) };

        let edges: Tile<i32, { [DV] }> = unsafe { node_edges::<DV>(vn_edges, v) };
        let valid: Tile<bool, { [BLOCK, DV] }> = edge_mask::<BLOCK, DV>(edges);
        let at: Tile<i32, { [BLOCK, DV] }> = offsets::<BLOCK, DV>(edges, rows, b0, 1i32);
        let m: Tile<f32, { [BLOCK, DV] }> = unsafe { gather::<BLOCK, DV>(v2c, at, valid) };
        let zeros: Tile<f32, { [BLOCK, DV] }> = constant(0.0f32, shape![BLOCK, DV]);
        let at_state: Tile<i32, { [BLOCK, DV] }> =
            offsets::<BLOCK, DV>(edges, 1i32, b0, edge_stride);
        unsafe { scatter::<BLOCK, DV>(state_out, at_state, zeros - m, valid) };
    }
}

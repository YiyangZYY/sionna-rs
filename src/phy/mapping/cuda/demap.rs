//! The demapper's LLRs as one fused cutile-rs kernel.
//!
//! The maths and its readable version are in `../demap.rs`,
//! which this kernel is tested against; Sionna's version is `Demapper` in
//! `sionna/phy/mapping.py`. A kernel block handles `BLOCK` symbols and keeps
//! the whole constellation in registers, so each symbol's distances,
//! log-sum-exps and LLRs are computed without touching memory in between.
//!
//! Conventions, shared with `demap_grad.rs`:
//! - `y` and the constellation arrive as real pairs, `[n, 2]` and `[M, 2]`,
//!   PyTorch's `view_as_real` layout. A column is picked out by masking and
//!   summing along the pair axis: tiles cannot be sliced.
//! - a `[BLOCK, M]` tile holds one value per (symbol, constellation point);
//!   `[BLOCK, 2]` one value per (symbol, bit) for two bits.
//! - every tile dimension must be a power of two, which rules out a
//!   `[BLOCK, K]` tile for 64-QAM (`K` = 6). The LLRs are therefore written two
//!   bits at a time: the grid is (symbol blocks, `K`/2), and each block writes
//!   one pair of columns. So `K` must be even.
//! - `MAXLOG` is 1 for "maxlog" and 0 for "app". It is a generic, so each
//!   method compiles to its own kernel with no branch in it.
//! - the set of points whose `i`th label bit is 1 is built from the point
//!   index, as `label_bit` in the reference does, not read from a table.
//! - the noise variance is already clamped above zero by the caller.

/// LLRs for a block of symbols, two bits at a time.
#[cutile::module]
pub mod demap_kernel {
    use cutile::core::*;

    #[cutile::entry()]
    pub fn demap<const BLOCK: i32, const K: i32, const M: i32, const MAXLOG: i32>(
        llr: &mut Tensor<f32, { [BLOCK, 2] }>,
        y: &Tensor<f32, { [-1, 2] }>,
        no: &Tensor<f32, { [-1] }>,
        points: &Tensor<f32, { [M, 2] }>,
    ) {
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let b: i32 = block_id.0; // which block of symbols
        let j: i32 = block_id.1; // which pair of bits

        let per_symbol: Shape<{ [BLOCK] }> = shape![BLOCK];
        let per_point: Shape<{ [BLOCK, M] }> = shape![BLOCK, M];
        let pair: Shape<{ [BLOCK, 2] }> = shape![BLOCK, 2];
        let points_pair: Shape<{ [M, 2] }> = shape![M, 2];

        let zero_point: Tile<f32, { [BLOCK, M] }> = constant(0.0f32, per_point);
        let zero_pair: Tile<f32, { [BLOCK, 2] }> = constant(0.0f32, pair);
        let zero_p: Tile<f32, { [M, 2] }> = constant(0.0f32, points_pair);
        let ones_point: Tile<i32, { [BLOCK, M] }> = constant(1i32, per_point);
        let zero_col: Tile<i32, { [BLOCK, 2] }> = constant(0i32, pair);
        let zero_p_col: Tile<i32, { [M, 2] }> = constant(0i32, points_pair);
        // Tiles have no -inf literal; this is far below any exponent here.
        let huge: Tile<f32, { [BLOCK, M] }> = constant(1.0e30f32, per_point);
        let neg_inf: Tile<f32, { [BLOCK, M] }> = zero_point - huge;

        // Column 0 or 1 of a pair tile, used to pick a real or imaginary part.
        let pair_col: Tile<i32, { [2] }> = iota(shape![2]);
        let pair_col: Tile<i32, { [BLOCK, 2] }> = pair_col.reshape(shape![1, 2]).broadcast(pair);
        let is_real: Tile<bool, { [BLOCK, 2] }> = eq_tile(pair_col, zero_col);

        // This block's received symbols, split into real and imaginary parts.
        let y_tile: Tile<f32, { [BLOCK, 2] }> = y.partition(pair).load([b, 0i32]);
        let y_re: Tile<f32, { [BLOCK] }> = reduce_sum(select(is_real, y_tile, zero_pair), 1i32);
        let y_im: Tile<f32, { [BLOCK] }> = reduce_sum(select(is_real, zero_pair, y_tile), 1i32);

        // The whole constellation, split the same way.
        let p_col: Tile<i32, { [2] }> = iota(shape![2]);
        let p_col: Tile<i32, { [M, 2] }> = p_col.reshape(shape![1, 2]).broadcast(points_pair);
        let p_is_real: Tile<bool, { [M, 2] }> = eq_tile(p_col, zero_p_col);
        let p_tile: Tile<f32, { [M, 2] }> = points.partition(points_pair).load([0i32, 0i32]);
        let p_re: Tile<f32, { [M] }> = reduce_sum(select(p_is_real, p_tile, zero_p), 1i32);
        let p_im: Tile<f32, { [M] }> = reduce_sum(select(p_is_real, zero_p, p_tile), 1i32);

        let y_re: Tile<f32, { [BLOCK, M] }> = y_re.reshape(shape![BLOCK, 1]).broadcast(per_point);
        let y_im: Tile<f32, { [BLOCK, M] }> = y_im.reshape(shape![BLOCK, 1]).broadcast(per_point);
        let p_re: Tile<f32, { [BLOCK, M] }> = p_re.reshape(shape![1, M]).broadcast(per_point);
        let p_im: Tile<f32, { [BLOCK, M] }> = p_im.reshape(shape![1, M]).broadcast(per_point);

        // The exponents z(c) = -|y - c|^2 / no, one per (symbol, point).
        let no_tile: Tile<f32, { [BLOCK] }> = no.partition(per_symbol).load([b]);
        let no_tile: Tile<f32, { [BLOCK, M] }> =
            no_tile.reshape(shape![BLOCK, 1]).broadcast(per_point);
        let d_re: Tile<f32, { [BLOCK, M] }> = y_re - p_re;
        let d_im: Tile<f32, { [BLOCK, M] }> = y_im - p_im;
        let dist: Tile<f32, { [BLOCK, M] }> = d_re * d_re + d_im * d_im;
        let z: Tile<f32, { [BLOCK, M] }> = zero_point - dist / no_tile;

        let point_idx: Tile<i32, { [M] }> = iota(shape![M]);
        let point_idx: Tile<i32, { [BLOCK, M] }> =
            point_idx.reshape(shape![1, M]).broadcast(per_point);

        let mut acc: Tile<f32, { [BLOCK, 2] }> = zero_pair;
        for half in 0i32..2 {
            let i: i32 = 2i32 * j + half; // the bit this column holds

            // Label bit i of point m is bit i of m, most significant first.
            let shift_by: i32 = K - 1i32 - i;
            let shift: Tile<i32, { [BLOCK, M] }> = shift_by.broadcast(per_point);
            let label: Tile<i32, { [BLOCK, M] }> = andi(shri(point_idx, shift), ones_point);

            // The LLR of bit i: the sum over the points whose label bit is 1,
            // minus the sum over those whose label bit is 0.
            let mut llr_i: Tile<f32, { [BLOCK] }> = constant(0.0f32, per_symbol);
            for s in 0i32..2 {
                let wanted_bit: i32 = 1i32 - s;
                let wanted: Tile<i32, { [BLOCK, M] }> = wanted_bit.broadcast(per_point);
                let in_set: Tile<bool, { [BLOCK, M] }> = eq_tile(label, wanted);
                let masked: Tile<f32, { [BLOCK, M] }> = select(in_set, z, neg_inf);
                let largest: Tile<f32, { [BLOCK] }> = reduce_max(masked, 1i32);

                let term: Tile<f32, { [BLOCK] }> = if MAXLOG == 1i32 {
                    largest
                } else {
                    // log-sum-exp, shifted by the set's largest exponent so that
                    // nothing overflows. Points outside the set sit at -1e30 and
                    // contribute exactly zero.
                    let largest_tile: Tile<f32, { [BLOCK, M] }> =
                        largest.reshape(shape![BLOCK, 1]).broadcast(per_point);
                    let shifted: Tile<f32, { [BLOCK, M] }> = masked - largest_tile;
                    let total: Tile<f32, { [BLOCK] }> = reduce_sum(exp(shifted), 1i32);
                    largest + log(total)
                };

                let sign_of_set: i32 = 1i32 - 2i32 * s;
                let sign: f32 = convert_scalar(sign_of_set);
                let sign: Tile<f32, { [BLOCK] }> = sign.broadcast(per_symbol);
                llr_i = llr_i + term * sign;
            }

            // Place this bit's LLRs in its column of the output tile.
            let column: Tile<f32, { [BLOCK, 2] }> = llr_i.reshape(shape![BLOCK, 1]).broadcast(pair);
            let this_half: Tile<i32, { [BLOCK, 2] }> = half.broadcast(pair);
            let is_this_half: Tile<bool, { [BLOCK, 2] }> = eq_tile(pair_col, this_half);
            acc = acc + select(is_this_half, column, zero_pair);
        }
        llr.store(acc);
    }
}

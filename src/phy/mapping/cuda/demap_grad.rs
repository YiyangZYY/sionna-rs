//! The gradients of the demapper's LLRs as one fused cutile-rs kernel.
//!
//! The maths and its readable version are in
//! `../demap_grad.rs`. The distances are recomputed
//! rather than saved by the forward kernel. Conventions as in `demap.rs`.

/// The gradients of the LLRs with respect to `y` and `no`.
///
/// One block per block of symbols, looping over every bit: both outputs are
/// sums over all `K` bits, so splitting the bits across blocks would need
/// atomics.
#[cutile::module]
pub mod demap_grad_kernel {
    use cutile::core::*;

    #[cutile::entry()]
    pub fn demap_grad<const BLOCK: i32, const K: i32, const M: i32, const MAXLOG: i32>(
        grad_y: &mut Tensor<f32, { [BLOCK, 2] }>,
        grad_no: &mut Tensor<f32, { [BLOCK] }>,
        grad_llr: &Tensor<f32, { [-1, -1] }>,
        y: &Tensor<f32, { [-1, 2] }>,
        no: &Tensor<f32, { [-1] }>,
        points: &Tensor<f32, { [M, 2] }>,
    ) {
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let b: i32 = block_id.0;

        let per_symbol: Shape<{ [BLOCK] }> = shape![BLOCK];
        let per_point: Shape<{ [BLOCK, M] }> = shape![BLOCK, M];
        let pair: Shape<{ [BLOCK, 2] }> = shape![BLOCK, 2];
        let points_pair: Shape<{ [M, 2] }> = shape![M, 2];

        let zero_point: Tile<f32, { [BLOCK, M] }> = constant(0.0f32, per_point);
        let zero_pair: Tile<f32, { [BLOCK, 2] }> = constant(0.0f32, pair);
        let zero_p: Tile<f32, { [M, 2] }> = constant(0.0f32, points_pair);
        let ones_point: Tile<i32, { [BLOCK, M] }> = constant(1i32, per_point);
        let one_point: Tile<f32, { [BLOCK, M] }> = constant(1.0f32, per_point);
        let zero_col: Tile<i32, { [BLOCK, 2] }> = constant(0i32, pair);
        let zero_p_col: Tile<i32, { [M, 2] }> = constant(0i32, points_pair);
        let huge: Tile<f32, { [BLOCK, M] }> = constant(1.0e30f32, per_point);
        let neg_inf: Tile<f32, { [BLOCK, M] }> = zero_point - huge;

        // Everything up to the exponents is as in the forward kernel; the
        // distances are recomputed rather than stored and read back.
        let pair_col: Tile<i32, { [2] }> = iota(shape![2]);
        let pair_col: Tile<i32, { [BLOCK, 2] }> = pair_col.reshape(shape![1, 2]).broadcast(pair);
        let is_real: Tile<bool, { [BLOCK, 2] }> = eq_tile(pair_col, zero_col);

        let y_tile: Tile<f32, { [BLOCK, 2] }> = y.partition(pair).load([b, 0i32]);
        let y_re: Tile<f32, { [BLOCK] }> = reduce_sum(select(is_real, y_tile, zero_pair), 1i32);
        let y_im: Tile<f32, { [BLOCK] }> = reduce_sum(select(is_real, zero_pair, y_tile), 1i32);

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

        let no_flat: Tile<f32, { [BLOCK] }> = no.partition(per_symbol).load([b]);
        let no_tile: Tile<f32, { [BLOCK, M] }> =
            no_flat.reshape(shape![BLOCK, 1]).broadcast(per_point);
        let d_re: Tile<f32, { [BLOCK, M] }> = y_re - p_re;
        let d_im: Tile<f32, { [BLOCK, M] }> = y_im - p_im;
        let dist: Tile<f32, { [BLOCK, M] }> = d_re * d_re + d_im * d_im;
        let z: Tile<f32, { [BLOCK, M] }> = zero_point - dist / no_tile;

        let point_idx: Tile<i32, { [M] }> = iota(shape![M]);
        let point_idx: Tile<i32, { [BLOCK, M] }> =
            point_idx.reshape(shape![1, M]).broadcast(per_point);

        // How much weight each constellation point carries in this symbol's
        // LLRs, summed over the bits: W(c) in the reference version.
        let mut weight: Tile<f32, { [BLOCK, M] }> = zero_point;
        let pairs_of_bits: i32 = K / 2i32;
        for j in 0i32..pairs_of_bits {
            // The incoming gradient for this pair of bits.
            let grad_tile: Tile<f32, { [BLOCK, 2] }> = grad_llr.partition(pair).load([b, j]);
            for half in 0i32..2 {
                let i: i32 = 2i32 * j + half;
                let this_half: Tile<i32, { [BLOCK, 2] }> = half.broadcast(pair);
                let is_this_half: Tile<bool, { [BLOCK, 2] }> = eq_tile(pair_col, this_half);
                let grad_i: Tile<f32, { [BLOCK] }> =
                    reduce_sum(select(is_this_half, grad_tile, zero_pair), 1i32);
                let grad_i: Tile<f32, { [BLOCK, M] }> =
                    grad_i.reshape(shape![BLOCK, 1]).broadcast(per_point);

                let shift_by: i32 = K - 1i32 - i;
                let shift: Tile<i32, { [BLOCK, M] }> = shift_by.broadcast(per_point);
                let label: Tile<i32, { [BLOCK, M] }> = andi(shri(point_idx, shift), ones_point);

                for s in 0i32..2 {
                    let wanted_bit: i32 = 1i32 - s;
                    let wanted: Tile<i32, { [BLOCK, M] }> = wanted_bit.broadcast(per_point);
                    let in_set: Tile<bool, { [BLOCK, M] }> = eq_tile(label, wanted);
                    let masked: Tile<f32, { [BLOCK, M] }> = select(in_set, z, neg_inf);
                    let largest: Tile<f32, { [BLOCK] }> = reduce_max(masked, 1i32);
                    let largest_tile: Tile<f32, { [BLOCK, M] }> =
                        largest.reshape(shape![BLOCK, 1]).broadcast(per_point);

                    let share: Tile<f32, { [BLOCK, M] }> = if MAXLOG == 1i32 {
                        // All of the gradient goes to the largest term. On a tie
                        // it goes to the lowest point index, as `torch.max` does.
                        let is_largest: Tile<bool, { [BLOCK, M] }> = eq_tile(masked, largest_tile);
                        let out_of_range: i32 = M;
                        let big: Tile<i32, { [BLOCK, M] }> = out_of_range.broadcast(per_point);
                        let candidates: Tile<i32, { [BLOCK, M] }> =
                            select(is_largest, point_idx, big);
                        let first: Tile<i32, { [BLOCK] }> = reduce_min(candidates, 1i32);
                        let first: Tile<i32, { [BLOCK, M] }> =
                            first.reshape(shape![BLOCK, 1]).broadcast(per_point);
                        let is_first: Tile<bool, { [BLOCK, M] }> = eq_tile(point_idx, first);
                        select(is_first, one_point, zero_point)
                    } else {
                        // Each point's share of its set's sum: exp(z - log-sum-exp).
                        let shifted: Tile<f32, { [BLOCK, M] }> = masked - largest_tile;
                        let total: Tile<f32, { [BLOCK] }> = reduce_sum(exp(shifted), 1i32);
                        let log_total: Tile<f32, { [BLOCK] }> = log(total);
                        let log_total: Tile<f32, { [BLOCK, M] }> =
                            log_total.reshape(shape![BLOCK, 1]).broadcast(per_point);
                        exp(shifted - log_total)
                    };

                    let sign_of_set: i32 = 1i32 - 2i32 * s;
                    let sign: f32 = convert_scalar(sign_of_set);
                    let sign: Tile<f32, { [BLOCK, M] }> = sign.broadcast(per_point);
                    weight = weight + grad_i * share * sign;
                }
            }
        }

        // Chain rule: dz/dy = -2 (y - c) / no, dz/dno = |y - c|^2 / no^2.
        let minus_two: Tile<f32, { [BLOCK, M] }> = constant(-2.0f32, per_point);
        let scaled: Tile<f32, { [BLOCK, M] }> = minus_two * weight / no_tile;
        let g_re: Tile<f32, { [BLOCK] }> = reduce_sum(scaled * d_re, 1i32);
        let g_im: Tile<f32, { [BLOCK] }> = reduce_sum(scaled * d_im, 1i32);
        let g_no: Tile<f32, { [BLOCK] }> = reduce_sum(weight * dist / (no_tile * no_tile), 1i32);

        // Write the two real parts back as one [BLOCK, 2] pair tile.
        let g_re: Tile<f32, { [BLOCK, 2] }> = g_re.reshape(shape![BLOCK, 1]).broadcast(pair);
        let g_im: Tile<f32, { [BLOCK, 2] }> = g_im.reshape(shape![BLOCK, 1]).broadcast(pair);
        grad_y.store(select(is_real, g_re, g_im));
        grad_no.store(g_no);
    }
}

//! Fused QAM map -> Philox-4x32-10 channel -> demap as one cutile-rs kernel.
//!
//! The maths and its readable version are in `../channel.rs` and
//! `src/philox.rs`, which this kernel is tested against.
//!
//! Each kernel block handles `BLOCK` symbols in parallel:
//! 1. Reads `K` bits per symbol and gathers the constellation point `(x_re, x_im)`;
//! 2. Runs Philox-4x32-10 + Box-Muller in registers from `rng = [seed_lo,
//!    seed_hi, off_lo, off_hi]` to produce complex AWGN `n ~ CN(0, 1)` (output
//!    words 0 and 1) and, over Rayleigh, the gain `h ~ CN(0, 1)` (words 2, 3);
//! 3. Forms `y = h x + sigma * n` in registers (`h = 1` over AWGN; no
//!    intermediate symbol/noise DRAM);
//! 4. Demaps `y` against all `M = 2^K` faded points `h p` (`app` or `maxlog`)
//!    and writes the `K` bit logits directly to `llr`.

#[cutile::module]
pub mod channel_kernel {
    use cutile::core::*;

    unsafe fn load_u32_scalar<const BLOCK: i32>(
        base: *const u32,
        idx: i32,
    ) -> Tile<u32, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let p: PointerTile<*const u32, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*const u32, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*const u32, { [BLOCK] }> = p.broadcast(shape);
        let offs: Tile<i32, { [BLOCK] }> = idx.broadcast(shape);
        let ptrs: PointerTile<*const u32, { [BLOCK] }> = ptrs.offset_tile(offs);
        let loaded: (Tile<u32, { [BLOCK] }>, Token) = unsafe {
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

    unsafe fn gather_f32<const BLOCK: i32>(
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

    unsafe fn gather_u8<const BLOCK: i32>(
        base: *const u8,
        offs: Tile<i32, { [BLOCK] }>,
    ) -> Tile<u8, { [BLOCK] }> {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let p: PointerTile<*const u8, { [] }> = pointer_to_tile(base);
        let p: PointerTile<*const u8, { [1] }> = p.reshape(shape![1]);
        let ptrs: PointerTile<*const u8, { [BLOCK] }> = p.broadcast(shape);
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
        loaded.0
    }

    unsafe fn scatter_f32<const BLOCK: i32>(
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

    /// Maps `BLOCK` symbols of `K` bits, passes them through the Philox
    /// channel (AWGN, or Rayleigh if `RAYLEIGH == 1`), and writes `K` LLRs per symbol.
    #[cutile::entry()]
    pub unsafe fn map_channel_demap<
        const BLOCK: i32,
        const K: i32,
        const M: i32,
        const MAXLOG: i32,
        const RAYLEIGH: i32,
    >(
        llr: *mut f32,
        bits: *const u8,
        points: *const f32,
        rng: *const u32,
        no: f32,
        sigma: f32,
    ) {
        let block_id: (i32, i32, i32) = get_tile_block_id();
        let b0: i32 = block_id.0 * BLOCK;

        let per_sym: Shape<{ [BLOCK] }> = shape![BLOCK];
        let per_point: Shape<{ [BLOCK, M] }> = shape![BLOCK, M];
        let b_idx: Tile<i32, { [BLOCK] }> = iota(per_sym) + b0.broadcast(per_sym);
        let b_u32: Tile<u32, { [BLOCK] }> = bitcast(b_idx);

        // 1. Philox-4x32-10 complex normal draw CN(0, 1) for each symbol.
        let mut k0: Tile<u32, { [BLOCK] }> = unsafe { load_u32_scalar::<BLOCK>(rng, 0i32) };
        let mut k1: Tile<u32, { [BLOCK] }> = unsafe { load_u32_scalar::<BLOCK>(rng, 1i32) };
        let off_lo: Tile<u32, { [BLOCK] }> = unsafe { load_u32_scalar::<BLOCK>(rng, 2i32) };
        let off_hi: Tile<u32, { [BLOCK] }> = unsafe { load_u32_scalar::<BLOCK>(rng, 3i32) };

        let mut c0: Tile<u32, { [BLOCK] }> = off_lo + b_u32;
        let u32_zero: Tile<u32, { [BLOCK] }> = constant(0u32, per_sym);
        let u32_one: Tile<u32, { [BLOCK] }> = constant(1u32, per_sym);
        let carry: Tile<u32, { [BLOCK] }> = select(lt_tile(c0, off_lo), u32_one, u32_zero);
        let mut c1: Tile<u32, { [BLOCK] }> = off_hi + carry;
        let mut c2: Tile<u32, { [BLOCK] }> = u32_zero;
        let mut c3: Tile<u32, { [BLOCK] }> = u32_zero;

        // cutile encodes integer `constant(...)` via signed i32/i64 parse, so
        // u32 constants with bit 31 set (W0, W1) are bitcast from i32, and all
        // literals are written in plain base-10.
        let m0: Tile<u64, { [BLOCK] }> = constant(3528531795u64, per_sym);
        let m1: Tile<u64, { [BLOCK] }> = constant(3449720151u64, per_sym);
        let w0_i32: Tile<i32, { [BLOCK] }> = constant(-1640531527i32, per_sym);
        let w1_i32: Tile<i32, { [BLOCK] }> = constant(-1150833019i32, per_sym);
        let w0: Tile<u32, { [BLOCK] }> = bitcast(w0_i32);
        let w1: Tile<u32, { [BLOCK] }> = bitcast(w1_i32);
        let sh32: Tile<u64, { [BLOCK] }> = constant(32u64, per_sym);
        let mask32: Tile<u64, { [BLOCK] }> = constant(4294967295u64, per_sym);

        for _round in 0i32..10i32 {
            let c0_64: Tile<u64, { [BLOCK] }> = exti(c0);
            let c2_64: Tile<u64, { [BLOCK] }> = exti(c2);
            let p0: Tile<u64, { [BLOCK] }> = m0 * c0_64;
            let p1: Tile<u64, { [BLOCK] }> = m1 * c2_64;
            let p0_lo: Tile<u64, { [BLOCK] }> = andi(p0, mask32);
            let p1_lo: Tile<u64, { [BLOCK] }> = andi(p1, mask32);
            let p0_hi: Tile<u64, { [BLOCK] }> = shri(p0, sh32);
            let p1_hi: Tile<u64, { [BLOCK] }> = shri(p1, sh32);
            let lo0: Tile<u32, { [BLOCK] }> = trunci(p0_lo, overflow::NoUnsignedWrap);
            let hi0: Tile<u32, { [BLOCK] }> = trunci(p0_hi, overflow::NoUnsignedWrap);
            let lo1: Tile<u32, { [BLOCK] }> = trunci(p1_lo, overflow::NoUnsignedWrap);
            let hi1: Tile<u32, { [BLOCK] }> = trunci(p1_hi, overflow::NoUnsignedWrap);
            let next_c0: Tile<u32, { [BLOCK] }> = xori(xori(hi1, c1), k0);
            let next_c2: Tile<u32, { [BLOCK] }> = xori(xori(hi0, c3), k1);
            c0 = next_c0;
            c1 = lo1;
            c2 = next_c2;
            c3 = lo0;
            k0 = k0 + w0;
            k1 = k1 + w1;
        }

        let sh8: Tile<u32, { [BLOCK] }> = constant(8u32, per_sym);
        let half: Tile<f32, { [BLOCK] }> = constant(0.5f32, per_sym);
        let inv24: Tile<f32, { [BLOCK] }> = constant(5.960_464_5e-8f32, per_sym);
        let tau: Tile<f32, { [BLOCK] }> = constant(6.283_185_5f32, per_sym);
        let zero_sym: Tile<f32, { [BLOCK] }> = constant(0.0f32, per_sym);

        let c0_24: Tile<u32, { [BLOCK] }> = shri(c0, sh8);
        let c1_24: Tile<u32, { [BLOCK] }> = shri(c1, sh8);
        let f0: Tile<f32, { [BLOCK] }> = convert_tile(c0_24);
        let f1: Tile<f32, { [BLOCK] }> = convert_tile(c1_24);
        let u0: Tile<f32, { [BLOCK] }> = (f0 + half) * inv24;
        let u1: Tile<f32, { [BLOCK] }> = (f1 + half) * inv24;
        let rad: Tile<f32, { [BLOCK] }> =
            sqrt(zero_sym - log(u0), rounding::NearestEven, ftz::Disabled);
        let theta: Tile<f32, { [BLOCK] }> = tau * u1;
        let n_re: Tile<f32, { [BLOCK] }> = rad * cos(theta);
        let n_im: Tile<f32, { [BLOCK] }> = rad * sin(theta);

        // The Rayleigh gain h ~ CN(0, 1), Box-Muller on the other two words.
        let c2_24: Tile<u32, { [BLOCK] }> = shri(c2, sh8);
        let c3_24: Tile<u32, { [BLOCK] }> = shri(c3, sh8);
        let f2: Tile<f32, { [BLOCK] }> = convert_tile(c2_24);
        let f3: Tile<f32, { [BLOCK] }> = convert_tile(c3_24);
        let u2: Tile<f32, { [BLOCK] }> = (f2 + half) * inv24;
        let u3: Tile<f32, { [BLOCK] }> = (f3 + half) * inv24;
        let rad_h: Tile<f32, { [BLOCK] }> =
            sqrt(zero_sym - log(u2), rounding::NearestEven, ftz::Disabled);
        let theta_h: Tile<f32, { [BLOCK] }> = tau * u3;
        let h_re: Tile<f32, { [BLOCK] }> = rad_h * cos(theta_h);
        let h_im: Tile<f32, { [BLOCK] }> = rad_h * sin(theta_h);

        // 2. Map K bits per symbol to constellation index `sym_idx` (MSB first).
        let k_tile: Tile<i32, { [BLOCK] }> = K.broadcast(per_sym);
        let two_i: Tile<i32, { [BLOCK] }> = constant(2i32, per_sym);
        let one_u8: Tile<u8, { [BLOCK] }> = constant(1u8, per_sym);
        let mut sym_idx: Tile<i32, { [BLOCK] }> = constant(0i32, per_sym);
        for i in 0i32..K {
            let bit_off: Tile<i32, { [BLOCK] }> = b_idx * k_tile + i.broadcast(per_sym);
            let raw_b: Tile<u8, { [BLOCK] }> = unsafe { gather_u8::<BLOCK>(bits, bit_off) };
            let masked_b: Tile<u8, { [BLOCK] }> = andi(raw_b, one_u8);
            let b_i32: Tile<i32, { [BLOCK] }> = exti(masked_b);
            sym_idx = sym_idx * two_i + b_i32;
        }
        let one_i: Tile<i32, { [BLOCK] }> = constant(1i32, per_sym);
        let x_re: Tile<f32, { [BLOCK] }> = unsafe { gather_f32::<BLOCK>(points, sym_idx * two_i) };
        let x_im: Tile<f32, { [BLOCK] }> =
            unsafe { gather_f32::<BLOCK>(points, sym_idx * two_i + one_i) };

        // 3. Fade and add AWGN in registers: y = h x + sigma * n.
        let hx_re: Tile<f32, { [BLOCK] }> = if RAYLEIGH == 1i32 {
            h_re * x_re - h_im * x_im
        } else {
            x_re
        };
        let hx_im: Tile<f32, { [BLOCK] }> = if RAYLEIGH == 1i32 {
            h_re * x_im + h_im * x_re
        } else {
            x_im
        };
        let sig_tile: Tile<f32, { [BLOCK] }> = sigma.broadcast(per_sym);
        let y_re: Tile<f32, { [BLOCK] }> = hx_re + sig_tile * n_re;
        let y_im: Tile<f32, { [BLOCK] }> = hx_im + sig_tile * n_im;

        // 4. Load constellation points [M] (real and imag) and demap.
        let p_shape: Shape<{ [M] }> = shape![M];
        let p_idx: Tile<i32, { [M] }> = iota(p_shape);
        let p_two: Tile<i32, { [M] }> = constant(2i32, p_shape);
        let p_one: Tile<i32, { [M] }> = constant(1i32, p_shape);
        let p_base: PointerTile<*const f32, { [] }> = pointer_to_tile(points);
        let p_1d: PointerTile<*const f32, { [1] }> = p_base.reshape(shape![1]);
        let p_ptrs: PointerTile<*const f32, { [M] }> = p_1d.broadcast(p_shape);
        let p_re_ptrs: PointerTile<*const f32, { [M] }> = p_ptrs.offset_tile(p_idx * p_two);
        let p_im_ptrs: PointerTile<*const f32, { [M] }> = p_ptrs.offset_tile(p_idx * p_two + p_one);
        let p_re_l: (Tile<f32, { [M] }>, Token) = unsafe {
            load_ptr_tko(
                p_re_ptrs,
                ordering::Weak,
                None::<scope::TileBlock>,
                None,
                None,
                None,
                Latency::<0>,
            )
        };
        let p_im_l: (Tile<f32, { [M] }>, Token) = unsafe {
            load_ptr_tko(
                p_im_ptrs,
                ordering::Weak,
                None::<scope::TileBlock>,
                None,
                None,
                None,
                Latency::<0>,
            )
        };

        let y_re_2d: Tile<f32, { [BLOCK, M] }> =
            y_re.reshape(shape![BLOCK, 1]).broadcast(per_point);
        let y_im_2d: Tile<f32, { [BLOCK, M] }> =
            y_im.reshape(shape![BLOCK, 1]).broadcast(per_point);
        let p_re_2d: Tile<f32, { [BLOCK, M] }> =
            p_re_l.0.reshape(shape![1, M]).broadcast(per_point);
        let p_im_2d: Tile<f32, { [BLOCK, M] }> =
            p_im_l.0.reshape(shape![1, M]).broadcast(per_point);
        // The faded points h p each symbol's receiver compares y with.
        let h_re_2d: Tile<f32, { [BLOCK, M] }> =
            h_re.reshape(shape![BLOCK, 1]).broadcast(per_point);
        let h_im_2d: Tile<f32, { [BLOCK, M] }> =
            h_im.reshape(shape![BLOCK, 1]).broadcast(per_point);
        let q_re_2d: Tile<f32, { [BLOCK, M] }> = if RAYLEIGH == 1i32 {
            h_re_2d * p_re_2d - h_im_2d * p_im_2d
        } else {
            p_re_2d
        };
        let q_im_2d: Tile<f32, { [BLOCK, M] }> = if RAYLEIGH == 1i32 {
            h_re_2d * p_im_2d + h_im_2d * p_re_2d
        } else {
            p_im_2d
        };

        let zero_p: Tile<f32, { [BLOCK, M] }> = constant(0.0f32, per_point);
        let huge: Tile<f32, { [BLOCK, M] }> = constant(1.0e30f32, per_point);
        let neg_inf: Tile<f32, { [BLOCK, M] }> = zero_p - huge;
        let no_2d: Tile<f32, { [BLOCK, M] }> = no.broadcast(per_point);
        let d_re: Tile<f32, { [BLOCK, M] }> = y_re_2d - q_re_2d;
        let d_im: Tile<f32, { [BLOCK, M] }> = y_im_2d - q_im_2d;
        let z: Tile<f32, { [BLOCK, M] }> = zero_p - (d_re * d_re + d_im * d_im) / no_2d;

        let point_idx: Tile<i32, { [BLOCK, M] }> = p_idx.reshape(shape![1, M]).broadcast(per_point);
        let ones_point: Tile<i32, { [BLOCK, M] }> = constant(1i32, per_point);

        for i in 0i32..K {
            let shift: Tile<i32, { [BLOCK, M] }> = (K - 1i32 - i).broadcast(per_point);
            let label: Tile<i32, { [BLOCK, M] }> = andi(shri(point_idx, shift), ones_point);

            let mut llr_i: Tile<f32, { [BLOCK] }> = zero_sym;
            for s in 0i32..2i32 {
                let wanted: Tile<i32, { [BLOCK, M] }> = (1i32 - s).broadcast(per_point);
                let in_set: Tile<bool, { [BLOCK, M] }> = eq_tile(label, wanted);
                let masked: Tile<f32, { [BLOCK, M] }> = select(in_set, z, neg_inf);
                let largest: Tile<f32, { [BLOCK] }> = reduce_max(masked, 1i32);
                let term: Tile<f32, { [BLOCK] }> = if MAXLOG == 1i32 {
                    largest
                } else {
                    let largest_2d: Tile<f32, { [BLOCK, M] }> =
                        largest.reshape(shape![BLOCK, 1]).broadcast(per_point);
                    let total: Tile<f32, { [BLOCK] }> = reduce_sum(exp(masked - largest_2d), 1i32);
                    largest + log(total)
                };
                llr_i = if s == 0i32 {
                    llr_i + term
                } else {
                    llr_i - term
                };
            }

            let out_off: Tile<i32, { [BLOCK] }> = b_idx * k_tile + i.broadcast(per_sym);
            unsafe { scatter_f32::<BLOCK>(llr, out_off, llr_i) };
        }
    }
}

//! Lambertian polarization transfer, matching ../lambertian.rs.
//! Each lane handles one incident polarization of one slab hit.

#[cutile::module]
pub mod lambertian_kernel {
    use cutile::core::*;

    unsafe fn read<const BLOCK: i32>(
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

    unsafe fn write<const BLOCK: i32>(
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

    fn rotation<const BLOCK: i32>(
        x: Tile<f32, { [BLOCK] }>,
        y: Tile<f32, { [BLOCK] }>,
        z: Tile<f32, { [BLOCK] }>,
    ) -> (Tile<f32, { [BLOCK] }>, Tile<f32, { [BLOCK] }>) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let one: Tile<f32, { [BLOCK] }> = 1.0f32.broadcast(shape);
        let zero: Tile<f32, { [BLOCK] }> = 0.0f32.broadcast(shape);
        let pole = gt_tile(absf(z), 0.9999995f32.broadcast(shape));
        let rho = sqrt(x * x + y * y, rounding::NearestEven, ftz::Disabled);
        let axis = lt_tile(rho, 1.1920929e-5f32.broadcast(shape));
        let norm = rho
            * sqrt(
                max_tile(one - x * x, zero),
                rounding::NearestEven,
                ftz::Disabled,
            );
        let safe = select(gt_tile(norm, zero), norm, one);
        let sign = select(gt_tile(z, zero), zero - one, one);
        let c = select(axis, sign, (zero - z) * x / safe);
        let s = select(axis, zero, (zero - y) / safe);
        (select(pole, c, one), select(pole, s, zero))
    }

    #[cutile::entry(unchecked_accesses = true)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lambertian_field<const BLOCK: i32>(
        output: *mut f32,
        incident: *const f32,
        outgoing: *const f32,
        normals: *const f32,
        field: *const f32,
        reflected: *const f32,
        scattering: *const f32,
        xpd: *const f32,
        encoded_n: i32,
        encoded_ports: i32,
        sqrt_angle: f32,
    ) {
        let shape: Shape<{ [BLOCK] }> = shape![BLOCK];
        let pid: (i32, i32, i32) = get_tile_block_id();
        let lanes: Tile<i32, { [BLOCK] }> = iota(shape);
        let lane: Tile<i32, { [BLOCK] }> = (pid.0 * BLOCK).broadcast(shape) + lanes;
        let one: Tile<i32, { [BLOCK] }> = 1i32.broadcast(shape);
        let two: Tile<i32, { [BLOCK] }> = 2i32.broadcast(shape);
        let three: Tile<i32, { [BLOCK] }> = 3i32.broadcast(shape);
        let four: Tile<i32, { [BLOCK] }> = 4i32.broadcast(shape);
        let ports: Tile<i32, { [BLOCK] }> = (encoded_ports / 2i32).broadcast(shape);
        let n: Tile<i32, { [BLOCK] }> = (encoded_n / 2i32).broadcast(shape);
        let row = lane / ports;
        let port = lane - row * ports;
        let i = min_tile(row, n - one);
        let p = i * three;
        let xi = unsafe { read::<BLOCK>(incident, p) };
        let yi = unsafe { read::<BLOCK>(incident, p + one) };
        let zi = unsafe { read::<BLOCK>(incident, p + two) };
        let xo = unsafe { read::<BLOCK>(outgoing, p) };
        let yo = unsafe { read::<BLOCK>(outgoing, p + one) };
        let zo = unsafe { read::<BLOCK>(outgoing, p + two) };
        let nx = unsafe { read::<BLOCK>(normals, p) };
        let ny = unsafe { read::<BLOCK>(normals, p + one) };
        let nz = unsafe { read::<BLOCK>(normals, p + two) };
        let cosine = absf(nx * xo + ny * yo + nz * zo);
        let (ci, si) = rotation::<BLOCK>(xi, yi, zi);
        let (co, so) = rotation::<BLOCK>(xo, yo, zo);
        let j = i * four * ports + port;
        let f0 = unsafe { read::<BLOCK>(field, j) };
        let f1 = unsafe { read::<BLOCK>(field, j + ports) };
        let f2 = unsafe { read::<BLOCK>(field, j + two * ports) };
        let f3 = unsafe { read::<BLOCK>(field, j + three * ports) };
        let r0 = unsafe { read::<BLOCK>(reflected, j) };
        let r1 = unsafe { read::<BLOCK>(reflected, j + ports) };
        let r2 = unsafe { read::<BLOCK>(reflected, j + two * ports) };
        let r3 = unsafe { read::<BLOCK>(reflected, j + three * ports) };
        let input = sqrt(
            f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3,
            rounding::NearestEven,
            ftz::Disabled,
        );
        let response = sqrt(
            r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3,
            rounding::NearestEven,
            ftz::Disabled,
        );
        let ratio = response
            / select(
                gt_tile(input, 0.0f32.broadcast(shape)),
                input,
                1.0f32.broadcast(shape),
            );
        let scatter = unsafe { read::<BLOCK>(scattering, i) };
        let gain = scatter
            * sqrt_angle.broadcast(shape)
            * sqrt(
                cosine * 0.31830988618f32.broadcast(shape),
                rounding::NearestEven,
                ftz::Disabled,
            )
            * ratio;
        let a = unsafe { read::<BLOCK>(xpd, i * four) };
        let b = unsafe { read::<BLOCK>(xpd, i * four + one) };
        let c = unsafe { read::<BLOCK>(xpd, i * four + two) };
        let d = unsafe { read::<BLOCK>(xpd, i * four + three) };
        let u = ci * f0 + si * f1;
        let v = ci * f1 - si * f0;
        let w = ci * f2 + si * f3;
        let t = ci * f3 - si * f2;
        let ar = a * u + b * v;
        let br = c * u + d * v;
        let ai = a * w + b * t;
        let bi = c * w + d * t;
        let out = row * four * ports + port;
        unsafe {
            write::<BLOCK>(output, out, gain * (co * ar - so * br));
            write::<BLOCK>(output, out + ports, gain * (so * ar + co * br));
            write::<BLOCK>(output, out + two * ports, gain * (co * ai - so * bi));
            write::<BLOCK>(output, out + three * ports, gain * (so * ai + co * bi));
        }
    }
}

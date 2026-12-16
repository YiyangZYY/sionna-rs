//! BVH ray-tracing operations (`trace_closest` and `trace_occluded`) on raw buffers.
//!
//! On CPU, runs [`super::trace_closest_ray_view`] and [`super::trace_occluded_ray_view`]
//! (sequentially for small batches, rayon `par_chunks_mut` for large batches).
//! On CUDA, dispatches to the stackless cutile-rs kernels in `cuda/`.
//!
//! Layouts (all contiguous on `device`, `f32` / `i32` / `u8`):
//! - `node_bounds`: `[num_nodes, 6]` `f32`
//! - `node_meta`: `[num_nodes, 3]` `i32`
//! - `tri_v0`, `tri_e1`, `tri_e2`: `[num_tris, 3]` `f32`
//! - `tri_ids`: `[num_tris, 2]` `i32`
//! - `ray_orig`, `ray_dir`: `[num_rays, 3]` `f32`
//! - `out_t`: `[num_rays]` `f32`
//! - `out_uv`: `[num_rays, 2]` `f32`
//! - `out_ids`: `[num_rays, 2]` `i32`
//! - `out_normal`: `[num_rays, 3]` `f32`
//! - `out_occ`: `[num_rays]` `u8` (`0` = clear, `1` = occluded)

use super::{BvhView, trace_closest_ray_view, trace_occluded_ray_view};
use crate::{Device, Error, Result};
use rayon::prelude::*;

/// Rays per rayon chunk on CPU; batches at or below this run sequentially.
const CPU_CHUNK: usize = 256;

/// Traces `num_rays` closest-hit rays against a flattened BVH on `device`.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes in the module header,
/// and output buffers must not overlap input buffers.
#[allow(clippy::too_many_arguments)]
pub unsafe fn trace_closest(
    out_t: *mut f32,
    out_uv: *mut f32,
    out_ids: *mut i32,
    out_normal: *mut f32,
    ray_orig: *const f32,
    ray_dir: *const f32,
    node_bounds: *const f32,
    node_meta: *const i32,
    tri_v0: *const f32,
    tri_e1: *const f32,
    tri_e2: *const f32,
    tri_ids: *const i32,
    num_rays: usize,
    num_nodes: usize,
    num_tris: usize,
    t_min: f32,
    t_max: f32,
    device: Device,
) -> Result<()> {
    if num_rays == 0 {
        return Ok(());
    }
    match device {
        Device::Cpu => {
            // SAFETY: caller guarantees valid CPU slices for these sizes.
            let (out_t, out_uv, out_ids, out_normal) = unsafe {
                (
                    std::slice::from_raw_parts_mut(out_t, num_rays),
                    std::slice::from_raw_parts_mut(out_uv, num_rays * 2),
                    std::slice::from_raw_parts_mut(out_ids, num_rays * 2),
                    std::slice::from_raw_parts_mut(out_normal, num_rays * 3),
                )
            };
            if num_nodes == 0 || num_tris == 0 {
                out_t.fill(f32::INFINITY);
                out_uv.fill(0.0);
                out_ids.fill(-1);
                out_normal.fill(0.0);
                return Ok(());
            }
            let (orig, dir, bounds, meta, v0, e1, e2, ids) = unsafe {
                (
                    std::slice::from_raw_parts(ray_orig, num_rays * 3),
                    std::slice::from_raw_parts(ray_dir, num_rays * 3),
                    std::slice::from_raw_parts(node_bounds, num_nodes * 6),
                    std::slice::from_raw_parts(node_meta, num_nodes * 3),
                    std::slice::from_raw_parts(tri_v0, num_tris * 3),
                    std::slice::from_raw_parts(tri_e1, num_tris * 3),
                    std::slice::from_raw_parts(tri_e2, num_tris * 3),
                    std::slice::from_raw_parts(tri_ids, num_tris * 2),
                )
            };
            let view = BvhView {
                num_nodes,
                num_tris,
                node_bounds: bounds,
                node_meta: meta,
                tri_v0: v0,
                tri_e1: e1,
                tri_e2: e2,
                tri_ids: ids,
            };

            let run_range = |base: usize,
                             t_s: &mut [f32],
                             uv_s: &mut [f32],
                             id_s: &mut [i32],
                             n_s: &mut [f32]| {
                for i in 0..t_s.len() {
                    let r = base + i;
                    let o = [orig[3 * r], orig[3 * r + 1], orig[3 * r + 2]];
                    let d = [dir[3 * r], dir[3 * r + 1], dir[3 * r + 2]];
                    let hit = trace_closest_ray_view(&view, o, d, t_min, t_max);
                    t_s[i] = hit.t;
                    uv_s[2 * i] = hit.u;
                    uv_s[2 * i + 1] = hit.v;
                    id_s[2 * i] = hit.obj_id;
                    id_s[2 * i + 1] = hit.prim_id;
                    n_s[3 * i] = hit.normal[0];
                    n_s[3 * i + 1] = hit.normal[1];
                    n_s[3 * i + 2] = hit.normal[2];
                }
            };

            if num_rays <= CPU_CHUNK {
                run_range(0, out_t, out_uv, out_ids, out_normal);
            } else {
                out_t
                    .par_chunks_mut(CPU_CHUNK)
                    .zip(out_uv.par_chunks_mut(CPU_CHUNK * 2))
                    .zip(out_ids.par_chunks_mut(CPU_CHUNK * 2))
                    .zip(out_normal.par_chunks_mut(CPU_CHUNK * 3))
                    .enumerate()
                    .for_each(|(c, (((t_s, uv_s), id_s), n_s))| {
                        run_range(c * CPU_CHUNK, t_s, uv_s, id_s, n_s);
                    });
            }
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda()?;
            #[cfg(feature = "cuda")]
            {
                // SAFETY: forwarded from the caller.
                unsafe {
                    super::cuda::trace_closest(
                        out_t as u64,
                        out_uv as u64,
                        out_ids as u64,
                        out_normal as u64,
                        ray_orig as u64,
                        ray_dir as u64,
                        node_bounds as u64,
                        node_meta as u64,
                        tri_v0 as u64,
                        tri_e1 as u64,
                        tri_e2 as u64,
                        tri_ids as u64,
                        num_rays,
                        num_nodes,
                        num_tris,
                        t_min,
                        t_max,
                        index,
                        stream,
                    )
                }
            }
            #[cfg(not(feature = "cuda"))]
            unreachable!("check_cuda refuses every call without the cuda feature: {index} {stream}")
        }
    }
}

/// Traces `num_rays` occlusion (any-hit) rays against a flattened BVH on `device`.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes in the module header,
/// and `out_occ` must not overlap input buffers.
#[allow(clippy::too_many_arguments)]
pub unsafe fn trace_occluded(
    out_occ: *mut u8,
    ray_orig: *const f32,
    ray_dir: *const f32,
    node_bounds: *const f32,
    node_meta: *const i32,
    tri_v0: *const f32,
    tri_e1: *const f32,
    tri_e2: *const f32,
    num_rays: usize,
    num_nodes: usize,
    num_tris: usize,
    t_min: f32,
    t_max: f32,
    device: Device,
) -> Result<()> {
    if num_rays == 0 {
        return Ok(());
    }
    match device {
        Device::Cpu => {
            // SAFETY: caller guarantees valid CPU slices for these sizes.
            let out_occ = unsafe { std::slice::from_raw_parts_mut(out_occ, num_rays) };
            if num_nodes == 0 || num_tris == 0 {
                out_occ.fill(0);
                return Ok(());
            }
            let (orig, dir, bounds, meta, v0, e1, e2) = unsafe {
                (
                    std::slice::from_raw_parts(ray_orig, num_rays * 3),
                    std::slice::from_raw_parts(ray_dir, num_rays * 3),
                    std::slice::from_raw_parts(node_bounds, num_nodes * 6),
                    std::slice::from_raw_parts(node_meta, num_nodes * 3),
                    std::slice::from_raw_parts(tri_v0, num_tris * 3),
                    std::slice::from_raw_parts(tri_e1, num_tris * 3),
                    std::slice::from_raw_parts(tri_e2, num_tris * 3),
                )
            };
            let view = BvhView {
                num_nodes,
                num_tris,
                node_bounds: bounds,
                node_meta: meta,
                tri_v0: v0,
                tri_e1: e1,
                tri_e2: e2,
                tri_ids: &[],
            };

            let run_range = |base: usize, occ_s: &mut [u8]| {
                for (i, dst) in occ_s.iter_mut().enumerate() {
                    let r = base + i;
                    let o = [orig[3 * r], orig[3 * r + 1], orig[3 * r + 2]];
                    let d = [dir[3 * r], dir[3 * r + 1], dir[3 * r + 2]];
                    *dst = u8::from(trace_occluded_ray_view(&view, o, d, t_min, t_max));
                }
            };

            if num_rays <= CPU_CHUNK {
                run_range(0, out_occ);
            } else {
                out_occ
                    .par_chunks_mut(CPU_CHUNK)
                    .enumerate()
                    .for_each(|(c, occ_s)| run_range(c * CPU_CHUNK, occ_s));
            }
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda()?;
            #[cfg(feature = "cuda")]
            {
                // SAFETY: forwarded from the caller.
                unsafe {
                    super::cuda::trace_occluded(
                        out_occ as u64,
                        ray_orig as u64,
                        ray_dir as u64,
                        node_bounds as u64,
                        node_meta as u64,
                        tri_v0 as u64,
                        tri_e1 as u64,
                        tri_e2 as u64,
                        num_rays,
                        num_nodes,
                        num_tris,
                        t_min,
                        t_max,
                        index,
                        stream,
                    )
                }
            }
            #[cfg(not(feature = "cuda"))]
            unreachable!("check_cuda refuses every call without the cuda feature: {index} {stream}")
        }
    }
}

/// Fused multi-bounce planar radio-map ray tracing on `device` with on-chip Fibonacci generation.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes documented in `cuda::trace_radio_map_planar`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn trace_radio_map_planar(
    out_cells: *mut i32,
    out_contribs: *mut f32,
    ray_power: *const f32,
    obj_refl: *const f32,
    node_bounds: *const f32,
    node_meta: *const i32,
    tri_v0: *const f32,
    tri_e1: *const f32,
    tri_e2: *const f32,
    tri_ids: *const i32,
    plane_params: *const f32,
    num_rays_padded: usize,
    num_rays_logical: usize,
    num_nodes: usize,
    num_tris: usize,
    nx: i32,
    ny: i32,
    max_depth: i32,
    max_obj_id: i32,
    iso_power: i32,
    coeff: f32,
    device: Device,
) -> Result<()> {
    if num_rays_logical == 0 || max_depth <= 0 {
        return Ok(());
    }
    let md = max_depth as usize;
    let sink_cell = nx * ny;
    match device {
        Device::Cpu => {
            let (cells, contribs) = unsafe {
                (
                    std::slice::from_raw_parts_mut(out_cells, num_rays_padded * md),
                    std::slice::from_raw_parts_mut(out_contribs, num_rays_padded * md),
                )
            };
            cells.fill(sink_cell);
            contribs.fill(0.0);
            if num_nodes == 0 || num_tris == 0 {
                return Ok(());
            }
            let (pow_s, refl, bounds, meta, v0, e1, e2, ids, pp) = unsafe {
                (
                    if iso_power != 0 {
                        &[][..]
                    } else {
                        std::slice::from_raw_parts(ray_power, num_rays_logical)
                    },
                    std::slice::from_raw_parts(obj_refl, (max_obj_id.max(0) as usize) + 1),
                    std::slice::from_raw_parts(node_bounds, num_nodes * 6),
                    std::slice::from_raw_parts(node_meta, num_nodes * 3),
                    std::slice::from_raw_parts(tri_v0, num_tris * 3),
                    std::slice::from_raw_parts(tri_e1, num_tris * 3),
                    std::slice::from_raw_parts(tri_e2, num_tris * 3),
                    std::slice::from_raw_parts(tri_ids, num_tris * 2),
                    std::slice::from_raw_parts(plane_params, 20),
                )
            };
            let view = BvhView {
                num_nodes,
                num_tris,
                node_bounds: bounds,
                node_meta: meta,
                tri_v0: v0,
                tri_e1: e1,
                tri_e2: e2,
                tri_ids: ids,
            };
            let pc = [pp[0], pp[1], pp[2]];
            let pu = [pp[3], pp[4], pp[5]];
            let pv = [pp[6], pp[7], pp[8]];
            let pn = [pp[9], pp[10], pp[11]];
            let (inv_cs_x, inv_cs_y, half_sx, half_sy) = (pp[12], pp[13], pp[14], pp[15]);
            let tx_o = [pp[16], pp[17], pp[18]];
            let inv_n = pp[19];
            let golden_angle: f32 = 2.399_963_1;

            cells[..num_rays_logical * md]
                .par_chunks_mut(CPU_CHUNK * md)
                .zip(contribs[..num_rays_logical * md].par_chunks_mut(CPU_CHUNK * md))
                .enumerate()
                .for_each(|(c, (c_chunk, w_chunk))| {
                    let base = c * CPU_CHUNK;
                    let count = c_chunk.len() / md;
                    for i in 0..count {
                        let r = base + i;
                        let rf = r as f32;
                        let fy = 1.0 - 2.0 * (rf + 0.5) * inv_n;
                        let fr = (1.0 - fy * fy).max(0.0).sqrt();
                        let fphi = rf * golden_angle;
                        let mut o = tx_o;
                        let mut d = [fr * fphi.cos(), fy, fr * fphi.sin()];
                        let mut p = if iso_power != 0 { 1.0 } else { pow_s[r] };
                        if p <= 1.0e-12 {
                            continue;
                        }
                        for depth in 0..=md {
                            let hit = trace_closest_ray_view(&view, o, d, 1.0e-3, 1.0e9);
                            if depth >= 1 {
                                let denom = d[0] * pn[0] + d[1] * pn[1] + d[2] * pn[2];
                                if denom.abs() > 1.0e-6 {
                                    let t_plane = ((pc[0] - o[0]) * pn[0]
                                        + (pc[1] - o[1]) * pn[1]
                                        + (pc[2] - o[2]) * pn[2])
                                        / denom;
                                    if t_plane > 1.0e-3 && (hit.obj_id < 0 || t_plane < hit.t) {
                                        let px = o[0] + d[0] * t_plane - pc[0];
                                        let py = o[1] + d[1] * t_plane - pc[1];
                                        let pz = o[2] + d[2] * t_plane - pc[2];
                                        let lx = px * pu[0] + py * pu[1] + pz * pu[2];
                                        let ly = px * pv[0] + py * pv[1] + pz * pv[2];
                                        let ix = ((lx + half_sx) * inv_cs_x).floor() as i32;
                                        let iy = ((ly + half_sy) * inv_cs_y).floor() as i32;
                                        if ix >= 0 && ix < nx && iy >= 0 && iy < ny {
                                            let slot = i * md + (depth - 1);
                                            c_chunk[slot] = iy * nx + ix;
                                            w_chunk[slot] = coeff * p / denom.abs().max(1.0e-2);
                                        }
                                    }
                                }
                            }
                            if depth == md || hit.obj_id < 0 {
                                break;
                            }
                            let oid = hit.obj_id.clamp(0, max_obj_id) as usize;
                            p *= refl[oid];
                            if p <= 1.0e-12 {
                                break;
                            }
                            let mut n = hit.normal;
                            if d[0] * n[0] + d[1] * n[1] + d[2] * n[2] > 0.0 {
                                n = [-n[0], -n[1], -n[2]];
                            }
                            let two_dn = 2.0 * (d[0] * n[0] + d[1] * n[1] + d[2] * n[2]);
                            o = [
                                o[0] + d[0] * hit.t,
                                o[1] + d[1] * hit.t,
                                o[2] + d[2] * hit.t,
                            ];
                            d = [
                                d[0] - two_dn * n[0],
                                d[1] - two_dn * n[1],
                                d[2] - two_dn * n[2],
                            ];
                        }
                    }
                });
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda()?;
            #[cfg(feature = "cuda")]
            {
                unsafe {
                    super::cuda::trace_radio_map_planar(
                        out_cells as u64,
                        out_contribs as u64,
                        ray_power as u64,
                        obj_refl as u64,
                        node_bounds as u64,
                        node_meta as u64,
                        tri_v0 as u64,
                        tri_e1 as u64,
                        tri_e2 as u64,
                        tri_ids as u64,
                        plane_params as u64,
                        num_rays_padded,
                        num_rays_logical as i32,
                        num_nodes,
                        num_tris,
                        nx,
                        ny,
                        max_depth,
                        max_obj_id,
                        iso_power,
                        coeff,
                        index,
                        stream,
                    )
                }
            }
            #[cfg(not(feature = "cuda"))]
            unreachable!("check_cuda refuses every call without the cuda feature: {index} {stream}")
        }
    }
}

/// Fused Shoot-and-Bounce specular chain tracing on `device`.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes documented in `cuda::trace_sb_chains`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn trace_sb_chains(
    out_tris: *mut i32,
    node_bounds: *const f32,
    node_meta: *const i32,
    tri_v0: *const f32,
    tri_e1: *const f32,
    tri_e2: *const f32,
    num_rays_padded: usize,
    num_rays_logical: usize,
    num_nodes: usize,
    num_tris: usize,
    tx_x: f32,
    tx_y: f32,
    tx_z: f32,
    max_depth: i32,
    device: Device,
) -> Result<()> {
    if num_rays_logical == 0 || max_depth <= 0 {
        return Ok(());
    }
    match device {
        Device::Cpu => {
            let md = max_depth as usize;
            let out = unsafe { std::slice::from_raw_parts_mut(out_tris, num_rays_padded * md) };
            out.fill(-1);
            if num_nodes == 0 || num_tris == 0 {
                return Ok(());
            }
            let (bounds, meta, v0, e1, e2) = unsafe {
                (
                    std::slice::from_raw_parts(node_bounds, num_nodes * 6),
                    std::slice::from_raw_parts(node_meta, num_nodes * 3),
                    std::slice::from_raw_parts(tri_v0, num_tris * 3),
                    std::slice::from_raw_parts(tri_e1, num_tris * 3),
                    std::slice::from_raw_parts(tri_e2, num_tris * 3),
                )
            };
            let fake_ids = vec![0i32; num_tris * 2];
            let view = BvhView {
                num_nodes,
                num_tris,
                node_bounds: bounds,
                node_meta: meta,
                tri_v0: v0,
                tri_e1: e1,
                tri_e2: e2,
                tri_ids: &fake_ids,
            };
            let inv_n = 1.0f32 / (num_rays_logical as f32);
            let golden_angle: f32 = 2.399_963_1;
            out[..num_rays_logical * md]
                .par_chunks_mut(CPU_CHUNK * md)
                .enumerate()
                .for_each(|(c, chunk)| {
                    let base = c * CPU_CHUNK;
                    let count = chunk.len() / md;
                    for i in 0..count {
                        let rf = (base + i) as f32;
                        let fy = 1.0 - 2.0 * (rf + 0.5) * inv_n;
                        let fr = (1.0 - fy * fy).max(0.0).sqrt();
                        let fphi = rf * golden_angle;
                        let mut o = [tx_x, tx_y, tx_z];
                        let mut d = [fr * fphi.cos(), fy, fr * fphi.sin()];
                        for depth in 0..md {
                            let hit = trace_closest_ray_view(&view, o, d, 1.0e-3, 1.0e9);
                            if hit.prim_id < 0 {
                                break;
                            }
                            // prim_id is not raw tri_idx here, so CPU path uses trace_paths_cpu directly.
                            chunk[i * md + depth] = hit.prim_id;
                            let mut n = hit.normal;
                            if d[0] * n[0] + d[1] * n[1] + d[2] * n[2] > 0.0 {
                                n = [-n[0], -n[1], -n[2]];
                            }
                            let two_dn = 2.0 * (d[0] * n[0] + d[1] * n[1] + d[2] * n[2]);
                            o = [
                                o[0] + d[0] * hit.t,
                                o[1] + d[1] * hit.t,
                                o[2] + d[2] * hit.t,
                            ];
                            d = [
                                d[0] - two_dn * n[0],
                                d[1] - two_dn * n[1],
                                d[2] - two_dn * n[2],
                            ];
                        }
                    }
                });
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda()?;
            #[cfg(feature = "cuda")]
            {
                unsafe {
                    super::cuda::trace_sb_chains(
                        out_tris as u64,
                        node_bounds as u64,
                        node_meta as u64,
                        tri_v0 as u64,
                        tri_e1 as u64,
                        tri_e2 as u64,
                        num_rays_padded,
                        num_rays_logical as i32,
                        num_nodes,
                        num_tris,
                        tx_x,
                        tx_y,
                        tx_z,
                        max_depth,
                        index,
                        stream,
                    )
                }
            }
            #[cfg(not(feature = "cuda"))]
            unreachable!("check_cuda refuses every call without the cuda feature: {index} {stream}")
        }
    }
}

fn check_cuda() -> Result<()> {
    if !cfg!(feature = "cuda") {
        return Err(Error::Unsupported(
            "this build of sionna-rs has no CUDA kernels".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt::bvh::{Bvh, trace_closest_ray, trace_occluded_ray};

    #[test]
    fn cpu_ops_match_reference_across_chunks() {
        let verts = [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, -1.0, 3.0],
            [1.0, -1.0, 3.0],
            [0.0, 1.0, 3.0],
        ];
        let faces = [[0, 1, 2], [3, 4, 5]];
        let obj_ids = [1, 2];
        let bvh = Bvh::build(&verts, &faces, &obj_ids);

        let num_rays = 2 * CPU_CHUNK + 13;
        let mut orig = Vec::with_capacity(num_rays * 3);
        let mut dir = Vec::with_capacity(num_rays * 3);
        for i in 0..num_rays {
            let x = ((i % 17) as f32 - 8.0) * 0.2;
            let y = ((i % 13) as f32 - 6.0) * 0.2;
            orig.extend_from_slice(&[x, y, -2.0]);
            dir.extend_from_slice(&[0.0, 0.0, 1.0]);
        }

        let mut out_t = vec![0.0f32; num_rays];
        let mut out_uv = vec![0.0f32; num_rays * 2];
        let mut out_ids = vec![0i32; num_rays * 2];
        let mut out_normal = vec![0.0f32; num_rays * 3];
        let mut out_occ = vec![0u8; num_rays];

        unsafe {
            trace_closest(
                out_t.as_mut_ptr(),
                out_uv.as_mut_ptr(),
                out_ids.as_mut_ptr(),
                out_normal.as_mut_ptr(),
                orig.as_ptr(),
                dir.as_ptr(),
                bvh.node_bounds.as_ptr(),
                bvh.node_meta.as_ptr(),
                bvh.tri_v0.as_ptr(),
                bvh.tri_e1.as_ptr(),
                bvh.tri_e2.as_ptr(),
                bvh.tri_ids.as_ptr(),
                num_rays,
                bvh.num_nodes,
                bvh.num_tris,
                1e-4,
                100.0,
                Device::Cpu,
            )
            .unwrap();
            trace_occluded(
                out_occ.as_mut_ptr(),
                orig.as_ptr(),
                dir.as_ptr(),
                bvh.node_bounds.as_ptr(),
                bvh.node_meta.as_ptr(),
                bvh.tri_v0.as_ptr(),
                bvh.tri_e1.as_ptr(),
                bvh.tri_e2.as_ptr(),
                num_rays,
                bvh.num_nodes,
                bvh.num_tris,
                1e-4,
                100.0,
                Device::Cpu,
            )
            .unwrap();
        }

        for i in 0..num_rays {
            let o = [orig[3 * i], orig[3 * i + 1], orig[3 * i + 2]];
            let d = [dir[3 * i], dir[3 * i + 1], dir[3 * i + 2]];
            let expected = trace_closest_ray(&bvh, o, d, 1e-4, 100.0);
            let exp_occ = trace_occluded_ray(&bvh, o, d, 1e-4, 100.0);
            assert_eq!(out_t[i], expected.t);
            assert_eq!(out_ids[2 * i], expected.obj_id);
            assert_eq!(out_ids[2 * i + 1], expected.prim_id);
            assert_eq!(out_occ[i] != 0, exp_occ);
        }
    }

    #[test]
    fn empty_bvh_fills_miss_and_unoccluded() {
        let orig = [0.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
        let dir = [0.0f32, 0.0, 1.0, 0.0, 1.0, 0.0];
        let mut out_t = [0.0f32; 2];
        let mut out_uv = [1.0f32; 4];
        let mut out_ids = [5i32; 4];
        let mut out_normal = [1.0f32; 6];
        let mut out_occ = [1u8; 2];

        unsafe {
            trace_closest(
                out_t.as_mut_ptr(),
                out_uv.as_mut_ptr(),
                out_ids.as_mut_ptr(),
                out_normal.as_mut_ptr(),
                orig.as_ptr(),
                dir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                2,
                0,
                0,
                1e-4,
                100.0,
                Device::Cpu,
            )
            .unwrap();
            trace_occluded(
                out_occ.as_mut_ptr(),
                orig.as_ptr(),
                dir.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                2,
                0,
                0,
                1e-4,
                100.0,
                Device::Cpu,
            )
            .unwrap();
        }
        assert!(out_t.iter().all(|v| v.is_infinite()));
        assert_eq!(out_ids, [-1, -1, -1, -1]);
        assert_eq!(out_occ, [0, 0]);
    }
}

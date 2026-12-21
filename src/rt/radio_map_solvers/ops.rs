//! Device-dispatched batched multi-TX planar radio-map operations (CPU rayon + CUDA cutile-rs).

use super::planar::{PlanarMapParams, trace_planar_ray};
use crate::rt::bvh::BvhView;
use crate::{Device, Error, Result};
use rayon::prelude::*;

const CPU_CHUNK: usize = 256;

/// Fused multi-TX multi-bounce planar radio-map ray tracing on `device`.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes documented in `cuda::trace_radio_map_planar`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn trace_radio_map_planar(
    out_cells: *mut i32,
    out_contribs: *mut f32,
    tx_positions: *const f32,
    ray_power: *const f32,
    obj_refl: *const f32,
    node_bounds: *const f32,
    node_meta: *const i32,
    tri_v0: *const f32,
    tri_e1: *const f32,
    tri_e2: *const f32,
    tri_ids: *const i32,
    plane_params: *const f32,
    num_tx: usize,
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
    if num_tx == 0 || num_rays_logical == 0 || max_depth <= 0 {
        return Ok(());
    }
    let md = max_depth as usize;
    let sink_cell = nx * ny;
    match device {
        Device::Cpu => {
            let total_slots = num_tx * num_rays_padded * md;
            let (cells, contribs) = unsafe {
                (
                    std::slice::from_raw_parts_mut(out_cells, total_slots),
                    std::slice::from_raw_parts_mut(out_contribs, total_slots),
                )
            };
            cells.fill(sink_cell);
            contribs.fill(0.0);
            if num_nodes == 0 || num_tris == 0 {
                return Ok(());
            }
            let (tx_pos, pow_s, refl, bounds, meta, v0, e1, e2, ids, pp) = unsafe {
                (
                    std::slice::from_raw_parts(tx_positions, num_tx * 3),
                    if iso_power != 0 {
                        &[][..]
                    } else {
                        std::slice::from_raw_parts(ray_power, num_tx * num_rays_padded)
                    },
                    std::slice::from_raw_parts(obj_refl, (max_obj_id.max(0) as usize) + 1),
                    std::slice::from_raw_parts(node_bounds, num_nodes * 6),
                    std::slice::from_raw_parts(node_meta, num_nodes * 3),
                    std::slice::from_raw_parts(tri_v0, num_tris * 3),
                    std::slice::from_raw_parts(tri_e1, num_tris * 3),
                    std::slice::from_raw_parts(tri_e2, num_tris * 3),
                    std::slice::from_raw_parts(tri_ids, num_tris * 2),
                    std::slice::from_raw_parts(plane_params, 17),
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

            let tx_stride = num_rays_padded * md;
            cells
                .par_chunks_mut(tx_stride)
                .zip(contribs.par_chunks_mut(tx_stride))
                .enumerate()
                .for_each(|(t, (tx_cells, tx_contribs))| {
                    let tx_o = [tx_pos[3 * t], tx_pos[3 * t + 1], tx_pos[3 * t + 2]];
                    let params = PlanarMapParams::from_raw(pp, tx_o, nx, ny, md, max_obj_id, coeff);
                    let pow_base = t * num_rays_padded;
                    tx_cells[..num_rays_logical * md]
                        .par_chunks_mut(CPU_CHUNK * md)
                        .zip(tx_contribs[..num_rays_logical * md].par_chunks_mut(CPU_CHUNK * md))
                        .enumerate()
                        .for_each(|(c, (c_chunk, w_chunk))| {
                            let base = c * CPU_CHUNK;
                            let count = c_chunk.len() / md;
                            for i in 0..count {
                                let r = base + i;
                                let p0 = if iso_power != 0 {
                                    1.0
                                } else {
                                    pow_s[pow_base + r]
                                };
                                trace_planar_ray(
                                    &view,
                                    r,
                                    p0,
                                    refl,
                                    &params,
                                    &mut c_chunk[i * md..(i + 1) * md],
                                    &mut w_chunk[i * md..(i + 1) * md],
                                );
                            }
                        });
                });
            Ok(())
        }
        Device::Cuda { index, stream } => {
            if !cfg!(feature = "cuda") {
                return Err(Error::Unsupported(
                    "this build of sionna-rs has no CUDA kernels".into(),
                ));
            }
            #[cfg(feature = "cuda")]
            {
                unsafe {
                    super::cuda::trace_radio_map_planar(
                        out_cells as u64,
                        out_contribs as u64,
                        tx_positions as u64,
                        ray_power as u64,
                        obj_refl as u64,
                        node_bounds as u64,
                        node_meta as u64,
                        tri_v0 as u64,
                        tri_e1 as u64,
                        tri_e2 as u64,
                        tri_ids as u64,
                        plane_params as u64,
                        num_tx,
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
            unreachable!("checked above: {index} {stream}")
        }
    }
}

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

/// One flat TX/cell index and one contribution per ray, for scatter-add.
///
/// # Safety
/// All inputs must be live on `device` and contiguous. Origins and directions
/// have shape [rays, 3], next_hit, power and sites [rays], center [3], rotation
/// [3, 3] and cell_size [2]. Outputs must be disjoint, writable [rays] buffers
/// padded to the next multiple of BLOCK on CUDA and live until stream completion.
#[allow(clippy::too_many_arguments)]
pub unsafe fn project_planar_cells(
    indices: *mut i64,
    contributions: *mut f32,
    origins: *const f32,
    dirs: *const f32,
    next_hit: *const f32,
    power: *const f32,
    sites: *const i64,
    center: *const f32,
    rotation: *const f32,
    cell_size: *const f32,
    rays: usize,
    num_tx: i32,
    nx: i32,
    ny: i32,
    coefficient: f32,
    polarized: bool,
    device: Device,
) -> Result<()> {
    if rays == 0 {
        return Ok(());
    }
    if num_tx <= 0 || nx <= 0 || ny <= 0 {
        return Err(Error::Invalid(
            "grid dimensions and num_tx must be positive".into(),
        ));
    }
    let cells = (i64::from(nx) * i64::from(ny))
        .checked_mul(i64::from(num_tx))
        .ok_or_else(|| Error::Unsupported("planar indices exceed i64".into()))?;
    // Spread zero contributions over many valid cells to avoid an atomic hotspot.
    let buckets = cells.min(4096) as i32;
    let min_cos = if polarized { 1e-6 } else { 1e-2 };
    match device {
        Device::Cpu => {
            use std::slice::{from_raw_parts, from_raw_parts_mut};
            let grid = unsafe {
                super::planar::Projection {
                    center: &*center.cast(),
                    rotation: &*rotation.cast(),
                    cell_size: &*cell_size.cast(),
                    num_tx: num_tx.into(),
                    nx: nx.into(),
                    ny: ny.into(),
                    coefficient,
                    min_cos,
                }
            };
            let (origins, dirs, next_hit, power, sites, indices, contributions) = unsafe {
                (
                    from_raw_parts(origins.cast::<[f32; 3]>(), rays),
                    from_raw_parts(dirs.cast::<[f32; 3]>(), rays),
                    from_raw_parts(next_hit, rays),
                    from_raw_parts(power, rays),
                    from_raw_parts(sites, rays),
                    from_raw_parts_mut(indices, rays),
                    from_raw_parts_mut(contributions, rays),
                )
            };
            for i in 0..rays {
                (indices[i], contributions[i]) = grid
                    .project(&origins[i], &dirs[i], next_hit[i], power[i], sites[i])
                    .unwrap_or(((i % buckets as usize) as i64, 0.));
            }
            Ok(())
        }
        #[cfg(feature = "cuda")]
        Device::Cuda { index, stream } => unsafe {
            super::cuda::project_planar_cells(
                indices as u64,
                contributions as u64,
                origins as u64,
                dirs as u64,
                next_hit as u64,
                power as u64,
                sites as u64,
                center as u64,
                rotation as u64,
                cell_size as u64,
                rays,
                num_tx,
                nx,
                ny,
                buckets,
                coefficient,
                min_cos,
                index,
                stream,
            )
        },
        #[cfg(not(feature = "cuda"))]
        Device::Cuda { .. } => Err(Error::Unsupported(
            "this build of sionna-rs has no CUDA kernels".into(),
        )),
    }
}

/// Apply the XPD rotation and Lambertian gain to a batch of world fields.
///
/// # Safety
/// The seven contiguous inputs are incident, outgoing and normal vectors
/// [n,3], two fields [n,4,ports], scattering [n] and XPD [n,2,2].
/// The disjoint output is [n,4,ports], padded to BLOCK rows on CUDA.
/// All buffers must stay alive on the given device until completion.
pub unsafe fn lambertian_field(
    output: *mut f32,
    inputs: [*const f32; 7],
    n: usize,
    ports: usize,
    angle: f32,
    device: Device,
) -> Result<()> {
    if !(1..=2).contains(&ports) || !angle.is_finite() || angle < 0. {
        return Err(Error::Invalid(
            "invalid polarizations or solid angle".into(),
        ));
    }
    if n == 0 {
        return Ok(());
    }
    match device {
        Device::Cpu => {
            let [ki, ko, normal, field, reflected, scattering, xpd] = inputs;
            for i in 0..n {
                for p in 0..ports {
                    let offset = |j| (4 * i + j) * ports + p;
                    let read =
                        |a: *const f32| std::array::from_fn(|j| unsafe { *a.add(offset(j)) });
                    let out = unsafe {
                        super::lambertian::scatter(
                            *ki.cast::<[f32; 3]>().add(i),
                            *ko.cast::<[f32; 3]>().add(i),
                            *normal.cast::<[f32; 3]>().add(i),
                            read(field),
                            read(reflected),
                            *xpd.cast::<[f32; 4]>().add(i),
                            *scattering.add(i) * angle.sqrt(),
                        )
                    };
                    for (j, value) in out.into_iter().enumerate() {
                        unsafe {
                            *output.add(offset(j)) = value;
                        }
                    }
                }
            }
            Ok(())
        }
        #[cfg(feature = "cuda")]
        Device::Cuda { index, stream } => unsafe {
            super::cuda::lambertian_field(
                output as u64,
                inputs.map(|p| p as u64),
                n,
                ports,
                angle,
                index,
                stream,
            )
        },
        #[cfg(not(feature = "cuda"))]
        Device::Cuda { .. } => Err(Error::Unsupported(
            "this build of sionna-rs has no CUDA kernels".into(),
        )),
    }
}

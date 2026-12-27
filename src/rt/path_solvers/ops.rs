//! Path-solver operations on raw buffers, dispatching CPU vs CUDA.
//!
//! - [`trace_paths`]: full CPU Shoot-and-Bounce + Image Method path finder.
//! - [`refine_gpu_sb`]: CPU Image Method refinement of GPU-traced triangle chains.
//! - [`trace_sb_chains`]: Shoot-and-Bounce specular chain tracer (`Device::Cpu` rayon
//!   reference or `Device::Cuda` cutile-rs megakernel in `cuda/`).

use super::sb::{TraceConfig, TracedPaths, refine_gpu_sb_chains, trace_paths_cpu};
use crate::rt::bvh::{BvhView, trace_closest_ray_view};
use crate::{Device, Error, Result};
use rayon::prelude::*;

const CPU_CHUNK: usize = 256;

/// Traces validated LoS + specular/refraction/diffuse paths on CPU BVH buffers.
pub fn trace_paths(
    bvh: BvhView<'_>,
    tx_positions: &[[f32; 3]],
    rx_positions: &[[f32; 3]],
    cfg: TraceConfig,
) -> Result<TracedPaths> {
    if tx_positions.is_empty() || rx_positions.is_empty() {
        return Err(Error::Invalid(
            "num_tx and num_rx must both be positive".into(),
        ));
    }
    Ok(trace_paths_cpu(bvh, tx_positions, rx_positions, cfg))
}

/// Refines GPU-traced Shoot-and-Bounce triangle chains via exact Image Method on CPU.
pub fn refine_gpu_sb(
    bvh: BvhView<'_>,
    tx_positions: &[[f32; 3]],
    rx_positions: &[[f32; 3]],
    gpu_tris: &[i32],
    num_rays: usize,
    cfg: TraceConfig,
) -> Result<TracedPaths> {
    if tx_positions.is_empty() || rx_positions.is_empty() {
        return Err(Error::Invalid(
            "num_tx and num_rx must both be positive".into(),
        ));
    }
    Ok(refine_gpu_sb_chains(
        bvh,
        tx_positions,
        rx_positions,
        gpu_tris,
        num_rays,
        cfg,
    ))
}

/// Fused multi-TX Shoot-and-Bounce specular chain tracing on `device`.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes documented in `cuda::trace_sb_chains`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn trace_sb_chains(
    out_tris: *mut i32,
    tx_positions: *const f32,
    node_bounds: *const f32,
    node_meta: *const i32,
    tri_v0: *const f32,
    tri_e1: *const f32,
    tri_e2: *const f32,
    num_tx: usize,
    num_rays_padded: usize,
    num_rays_logical: usize,
    num_nodes: usize,
    num_tris: usize,
    max_depth: i32,
    device: Device,
) -> Result<()> {
    if num_tx == 0 || num_rays_logical == 0 || max_depth <= 0 {
        return Ok(());
    }
    match device {
        Device::Cpu => {
            let md = max_depth as usize;
            let out =
                unsafe { std::slice::from_raw_parts_mut(out_tris, num_tx * num_rays_padded * md) };
            out.fill(-1);
            if num_nodes == 0 || num_tris == 0 {
                return Ok(());
            }
            let (tx_pos, bounds, meta, v0, e1, e2) = unsafe {
                (
                    std::slice::from_raw_parts(tx_positions, num_tx * 3),
                    std::slice::from_raw_parts(node_bounds, num_nodes * 6),
                    std::slice::from_raw_parts(node_meta, num_nodes * 3),
                    std::slice::from_raw_parts(tri_v0, num_tris * 3),
                    std::slice::from_raw_parts(tri_e1, num_tris * 3),
                    std::slice::from_raw_parts(tri_e2, num_tris * 3),
                )
            };
            // The chain consumer indexes the BVH buffers directly. Ask the
            // closest-hit routine to return the packed index as prim_id.
            let mut packed_ids = vec![0i32; num_tris * 2];
            for index in 0..num_tris {
                packed_ids[2 * index + 1] = index as i32;
            }
            let view = BvhView {
                num_nodes,
                num_tris,
                node_bounds: bounds,
                node_meta: meta,
                tri_v0: v0,
                tri_e1: e1,
                tri_e2: e2,
                tri_ids: &packed_ids,
            };
            let inv_n = 1.0f32 / (num_rays_logical as f32);
            let golden_angle: f32 = 2.399_963_1;
            let tx_stride = num_rays_padded * md;
            out.par_chunks_mut(tx_stride)
                .enumerate()
                .for_each(|(t, tx_out)| {
                    let tx_o = [tx_pos[3 * t], tx_pos[3 * t + 1], tx_pos[3 * t + 2]];
                    tx_out[..num_rays_logical * md]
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
                                let mut o = tx_o;
                                let mut d = [fr * fphi.cos(), fy, fr * fphi.sin()];
                                for depth in 0..md {
                                    let hit = trace_closest_ray_view(&view, o, d, 1.0e-3, 1.0e9);
                                    if hit.prim_id < 0 {
                                        break;
                                    }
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
                        tx_positions as u64,
                        node_bounds as u64,
                        node_meta as u64,
                        tri_v0 as u64,
                        tri_e1 as u64,
                        tri_e2 as u64,
                        num_tx,
                        num_rays_padded,
                        num_rays_logical as i32,
                        num_nodes,
                        num_tris,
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

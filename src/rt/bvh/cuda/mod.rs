//! Launching the stackless BVH ray-tracing kernels on PyTorch's memory and stream.

mod bvh;

use crate::cuda::BLOCK;
use crate::cuda::borrow::context_and_stream;
use crate::cuda::kernel_cache::Variant;
use crate::{Error, Result};
use bvh::bvh_kernel;
use cutile::cuda_async::device_buffer::DevicePointer;
use cutile::prelude::*;

fn ptr<T>(p: u64) -> DevicePointer<T> {
    // SAFETY: address only; the caller guarantees live device memory.
    unsafe { DevicePointer::from_cu_deviceptr(p) }
}

fn check(num_rays: usize, num_nodes: usize, num_tris: usize) -> Result<u32> {
    if num_rays == 0 || !num_rays.is_multiple_of(BLOCK) {
        return Err(Error::Invalid(format!(
            "num_rays must be a positive multiple of {BLOCK}, got {num_rays}"
        )));
    }
    if num_nodes == 0 || num_tris == 0 {
        return Err(Error::Invalid(
            "BVH must contain at least one node and one triangle".into(),
        ));
    }
    let largest = (num_rays * 3).max(num_nodes * 6).max(num_tris * 3);
    if largest > i32::MAX as usize {
        return Err(Error::Unsupported(format!(
            "BVH buffer size ({largest}) overflows 32-bit offsets"
        )));
    }
    Ok((num_rays / BLOCK) as u32)
}

/// Queues the stackless `trace_closest` kernel on `stream`.
///
/// # Safety
/// Every pointer must be a live device buffer on GPU `device` of the sizes
/// documented in `../ops.rs`, kept alive until `stream` finishes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn trace_closest(
    out_t: u64,
    out_uv: u64,
    out_ids: u64,
    out_normal: u64,
    ray_orig: u64,
    ray_dir: u64,
    node_bounds: u64,
    node_meta: u64,
    tri_v0: u64,
    tri_e1: u64,
    tri_e2: u64,
    tri_ids: u64,
    num_rays: usize,
    num_nodes: usize,
    num_tris: usize,
    t_min: f32,
    t_max: f32,
    device: usize,
    stream: u64,
) -> Result<()> {
    let blocks = check(num_rays, num_nodes, num_tris)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;

    // SAFETY: forwarded from the caller; ordered by `stream`.
    let _ = unsafe {
        bvh_kernel::trace_closest(
            ptr::<f32>(out_t),
            ptr::<f32>(out_uv),
            ptr::<i32>(out_ids),
            ptr::<f32>(out_normal),
            ptr::<f32>(ray_orig),
            ptr::<f32>(ray_dir),
            ptr::<f32>(node_bounds),
            ptr::<i32>(node_meta),
            ptr::<f32>(tri_v0),
            ptr::<f32>(tri_e1),
            ptr::<f32>(tri_e2),
            ptr::<i32>(tri_ids),
            t_min,
            t_max,
        )
        .grid((blocks, 1, 1))
        .generics(vec![BLOCK.to_string()])
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("bvh trace_closest launch failed: {e:?}")))?;
    Ok(())
}

/// Queues the stackless `trace_occluded` kernel on `stream`.
///
/// # Safety
/// Every pointer must be a live device buffer on GPU `device` of the sizes
/// documented in `../ops.rs`, kept alive until `stream` finishes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn trace_occluded(
    out_occ: u64,
    ray_orig: u64,
    ray_dir: u64,
    node_bounds: u64,
    node_meta: u64,
    tri_v0: u64,
    tri_e1: u64,
    tri_e2: u64,
    num_rays: usize,
    num_nodes: usize,
    num_tris: usize,
    t_min: f32,
    t_max: f32,
    device: usize,
    stream: u64,
) -> Result<()> {
    let blocks = check(num_rays, num_nodes, num_tris)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;

    // SAFETY: forwarded from the caller; ordered by `stream`.
    let _ = unsafe {
        bvh_kernel::trace_occluded(
            ptr::<u8>(out_occ),
            ptr::<f32>(ray_orig),
            ptr::<f32>(ray_dir),
            ptr::<f32>(node_bounds),
            ptr::<i32>(node_meta),
            ptr::<f32>(tri_v0),
            ptr::<f32>(tri_e1),
            ptr::<f32>(tri_e2),
            t_min,
            t_max,
        )
        .grid((blocks, 1, 1))
        .generics(vec![BLOCK.to_string()])
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("bvh trace_occluded launch failed: {e:?}")))?;
    Ok(())
}

/// Queues the fused multi-bounce planar radio-map kernel on `stream`.
///
/// # Safety
/// Every pointer must be a live device buffer on GPU `device` of the sizes
/// documented in `../ops.rs`, kept alive until `stream` finishes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn trace_radio_map_planar(
    out_cells: u64,
    out_contribs: u64,
    ray_power: u64,
    obj_refl: u64,
    node_bounds: u64,
    node_meta: u64,
    tri_v0: u64,
    tri_e1: u64,
    tri_e2: u64,
    tri_ids: u64,
    plane_params: u64,
    num_rays_padded: usize,
    num_rays_logical: i32,
    num_nodes: usize,
    num_tris: usize,
    nx: i32,
    ny: i32,
    max_depth: i32,
    max_obj_id: i32,
    iso_power: i32,
    coeff: f32,
    device: usize,
    stream: u64,
) -> Result<()> {
    let blocks = check(num_rays_padded, num_nodes, num_tris)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;

    // SAFETY: forwarded from the caller; ordered by `stream`.
    let _ = unsafe {
        bvh_kernel::trace_radio_map_planar(
            ptr::<i32>(out_cells),
            ptr::<f32>(out_contribs),
            ptr::<f32>(ray_power),
            ptr::<f32>(obj_refl),
            ptr::<f32>(node_bounds),
            ptr::<i32>(node_meta),
            ptr::<f32>(tri_v0),
            ptr::<f32>(tri_e1),
            ptr::<f32>(tri_e2),
            ptr::<i32>(tri_ids),
            ptr::<f32>(plane_params),
            nx,
            ny,
            max_depth,
            max_obj_id,
            iso_power,
            num_rays_logical,
            coeff,
        )
        .grid((blocks, 1, 1))
        .generics(vec![BLOCK.to_string()])
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("bvh trace_radio_map_planar launch failed: {e:?}")))?;
    Ok(())
}

/// Queues the fused GPU Shoot-and-Bounce specular chain tracer on `stream`.
///
/// # Safety
/// Every pointer must be a live device buffer on GPU `device`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn trace_sb_chains(
    out_tris: u64,
    node_bounds: u64,
    node_meta: u64,
    tri_v0: u64,
    tri_e1: u64,
    tri_e2: u64,
    num_rays_padded: usize,
    num_rays_logical: i32,
    num_nodes: usize,
    num_tris: usize,
    tx_x: f32,
    tx_y: f32,
    tx_z: f32,
    max_depth: i32,
    device: usize,
    stream: u64,
) -> Result<()> {
    let blocks = check(num_rays_padded, num_nodes, num_tris)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let inv_num_rays = 1.0f32 / (num_rays_logical.max(1) as f32);

    let _ = unsafe {
        bvh_kernel::trace_sb_chains(
            ptr::<i32>(out_tris),
            ptr::<f32>(node_bounds),
            ptr::<i32>(node_meta),
            ptr::<f32>(tri_v0),
            ptr::<f32>(tri_e1),
            ptr::<f32>(tri_e2),
            tx_x,
            tx_y,
            tx_z,
            inv_num_rays,
            num_rays_logical,
            max_depth,
        )
        .grid((blocks, 1, 1))
        .generics(vec![BLOCK.to_string()])
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("bvh trace_sb_chains launch failed: {e:?}")))?;
    Ok(())
}

/// Every kernel this module launches, for filling the shipped kernel cache.
pub(crate) fn variants() -> Vec<Variant> {
    vec![
        Variant {
            ast: bvh_kernel::__module_ast_self,
            module: "bvh_kernel",
            function: "trace_closest",
            generics: vec![BLOCK.to_string()],
            params: Vec::new(),
            scalars: vec![
                "out_t",
                "out_uv",
                "out_ids",
                "out_normal",
                "ray_orig",
                "ray_dir",
                "node_bounds",
                "node_meta",
                "tri_v0",
                "tri_e1",
                "tri_e2",
                "tri_ids",
            ],
        },
        Variant {
            ast: bvh_kernel::__module_ast_self,
            module: "bvh_kernel",
            function: "trace_occluded",
            generics: vec![BLOCK.to_string()],
            params: Vec::new(),
            scalars: vec![
                "out_occ",
                "ray_orig",
                "ray_dir",
                "node_bounds",
                "node_meta",
                "tri_v0",
                "tri_e1",
                "tri_e2",
            ],
        },
        Variant {
            ast: bvh_kernel::__module_ast_self,
            module: "bvh_kernel",
            function: "trace_radio_map_planar",
            generics: vec![BLOCK.to_string()],
            params: Vec::new(),
            scalars: vec![
                "out_cells",
                "out_contribs",
                "ray_power",
                "obj_refl",
                "node_bounds",
                "node_meta",
                "tri_v0",
                "tri_e1",
                "tri_e2",
                "tri_ids",
                "plane_params",
            ],
        },
        Variant {
            ast: bvh_kernel::__module_ast_self,
            module: "bvh_kernel",
            function: "trace_sb_chains",
            generics: vec![BLOCK.to_string()],
            params: Vec::new(),
            scalars: vec![
                "out_tris",
                "node_bounds",
                "node_meta",
                "tri_v0",
                "tri_e1",
                "tri_e2",
            ],
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_need_padded_rays_and_nonempty_bvh() {
        assert!(check(BLOCK, 1, 1).is_ok());
        assert!(check(4 * BLOCK, 100, 50).is_ok());
        assert!(matches!(check(0, 1, 1), Err(Error::Invalid(_))));
        assert!(matches!(check(BLOCK + 1, 1, 1), Err(Error::Invalid(_))));
        assert!(matches!(check(BLOCK, 0, 1), Err(Error::Invalid(_))));
        assert!(matches!(check(BLOCK, 1, 0), Err(Error::Invalid(_))));
    }

    #[test]
    fn shipped_variants_count() {
        assert_eq!(variants().len(), 4);
    }
}

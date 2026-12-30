//! Launching the batched multi-TX planar radio-map cutile-rs kernel on PyTorch's memory and stream.

mod lambertian;
mod planar;

use lambertian::lambertian_kernel;

use crate::cuda::BLOCK;
use crate::cuda::borrow::context_and_stream;
use crate::cuda::kernel_cache::{Variant, dynamic_count};
use crate::{Error, Result};
use cutile::cuda_async::device_buffer::DevicePointer;
use cutile::prelude::*;
use planar::planar_radio_map_kernel;

fn ptr<T>(p: u64) -> DevicePointer<T> {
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
    Ok((num_rays / BLOCK) as u32)
}

/// Queues the fused multi-TX multi-bounce planar radio-map kernel on `stream`.
///
/// # Safety
/// Every pointer must be a live device buffer on GPU `device`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn trace_radio_map_planar(
    out_cells: u64,
    out_contribs: u64,
    tx_positions: u64,
    ray_power: u64,
    obj_refl: u64,
    node_bounds: u64,
    node_meta: u64,
    tri_v0: u64,
    tri_e1: u64,
    tri_e2: u64,
    tri_ids: u64,
    plane_params: u64,
    num_tx: usize,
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
    if num_tx == 0 {
        return Ok(());
    }
    let blocks = check(num_rays_padded, num_nodes, num_tris)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;

    let _ = unsafe {
        planar_radio_map_kernel::trace_radio_map_planar(
            ptr::<i32>(out_cells),
            ptr::<f32>(out_contribs),
            ptr::<f32>(tx_positions),
            ptr::<f32>(ray_power),
            ptr::<f32>(obj_refl),
            ptr::<f32>(node_bounds),
            ptr::<i32>(node_meta),
            ptr::<f32>(tri_v0),
            ptr::<f32>(tri_e1),
            ptr::<f32>(tri_e2),
            ptr::<i32>(tri_ids),
            ptr::<f32>(plane_params),
            dynamic_count(nx)?,
            dynamic_count(ny)?,
            dynamic_count(max_depth)?,
            dynamic_count(max_obj_id)?,
            dynamic_count(iso_power)?,
            dynamic_count(num_rays_logical)?,
            num_rays_padded as i32,
            coeff,
        )
        .grid((blocks, num_tx as u32, 1))
        .generics(vec![BLOCK.to_string()])
        .async_on(&stream)
    }
    .map_err(|e| {
        Error::Cuda(format!(
            "radio_map trace_radio_map_planar launch failed: {e:?}"
        ))
    })?;
    Ok(())
}

/// Queues an independent projection for each surviving ray segment.
///
/// # Safety
/// The device buffers must satisfy the contract in `ops::project_planar_cells`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn project_planar_cells(
    indices: u64,
    contributions: u64,
    origins: u64,
    dirs: u64,
    next_hit: u64,
    power: u64,
    sites: u64,
    center: u64,
    rotation: u64,
    cell_size: u64,
    rays: usize,
    num_tx: i32,
    nx: i32,
    ny: i32,
    buckets: i32,
    coefficient: f32,
    min_cos: f32,
    device: usize,
    stream: u64,
) -> Result<()> {
    if rays > i32::MAX as usize / 3 {
        return Err(Error::Unsupported("ray offsets exceed i32".into()));
    }
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let _ = unsafe {
        planar_radio_map_kernel::project_planar_cells(
            ptr::<i64>(indices),
            ptr::<f32>(contributions),
            ptr::<f32>(origins),
            ptr::<f32>(dirs),
            ptr::<f32>(next_hit),
            ptr::<f32>(power),
            ptr::<i64>(sites),
            ptr::<f32>(center),
            ptr::<f32>(rotation),
            ptr::<f32>(cell_size),
            dynamic_count(rays)?,
            dynamic_count(num_tx)?,
            dynamic_count(nx)?,
            dynamic_count(ny)?,
            dynamic_count(buckets)?,
            coefficient,
            min_cos,
        )
        .grid((rays.div_ceil(BLOCK) as u32, 1, 1))
        .generics(vec![BLOCK.to_string()])
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("project_planar_cells launch failed: {e:?}")))?;
    Ok(())
}

/// Queue Lambertian scattering for one or two polarizations per hit.
///
/// # Safety
/// Buffers follow the contract of `ops::lambertian_field`.
pub unsafe fn lambertian_field(
    output: u64,
    inputs: [u64; 7],
    n: usize,
    ports: usize,
    angle: f32,
    device: usize,
    stream: u64,
) -> Result<()> {
    if !(1..=2).contains(&ports) || n > (i32::MAX as usize / (4 * ports)) - BLOCK {
        return Err(Error::Unsupported(
            "Lambertian field offsets exceed i32".into(),
        ));
    }
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let [ki, ko, normal, field, reflected, scattering, xpd] = inputs.map(ptr::<f32>);
    let _ = unsafe {
        lambertian_kernel::lambertian_field(
            ptr::<f32>(output),
            ki,
            ko,
            normal,
            field,
            reflected,
            scattering,
            xpd,
            dynamic_count(n)?,
            dynamic_count(ports)?,
            angle.sqrt(),
        )
        .grid(((n * ports).div_ceil(BLOCK) as u32, 1, 1))
        .generics(vec![BLOCK.to_string()])
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("lambertian_field launch failed: {e:?}")))?;
    Ok(())
}

/// Every kernel this module launches, for filling the shipped kernel cache.
pub(crate) fn variants() -> Vec<Variant> {
    vec![
        Variant {
            ast: lambertian_kernel::__module_ast_self,
            module: "lambertian_kernel",
            function: "lambertian_field",
            generics: vec![BLOCK.to_string()],
            params: Vec::new(),
            scalars: vec![
                "output",
                "incident",
                "outgoing",
                "normals",
                "field",
                "reflected",
                "scattering",
                "xpd",
            ],
        },
        Variant {
            ast: planar_radio_map_kernel::__module_ast_self,
            module: "planar_radio_map_kernel",
            function: "trace_radio_map_planar",
            generics: vec![BLOCK.to_string()],
            params: Vec::new(),
            scalars: vec![
                "num_rays_padded",
                "out_cells",
                "out_contribs",
                "tx_positions",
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
            ast: planar_radio_map_kernel::__module_ast_self,
            module: "planar_radio_map_kernel",
            function: "project_planar_cells",
            generics: vec![BLOCK.to_string()],
            params: Vec::new(),
            scalars: vec![
                "indices",
                "contributions",
                "origins",
                "dirs",
                "next_hit",
                "power",
                "sites",
                "center",
                "rotation",
                "cell_size",
            ],
        },
    ]
}

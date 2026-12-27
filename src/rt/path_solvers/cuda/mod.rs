//! Launching the batched multi-TX Shoot-and-Bounce cutile-rs kernel on PyTorch's memory and stream.

mod sb;

use crate::cuda::BLOCK;
use crate::cuda::borrow::context_and_stream;
use crate::cuda::kernel_cache::{Variant, dynamic_count};
use crate::{Error, Result};
use cutile::cuda_async::device_buffer::DevicePointer;
use cutile::prelude::*;
use sb::sb_kernel;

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

/// Queues the fused multi-TX GPU Shoot-and-Bounce specular chain tracer on `stream`.
///
/// # Safety
/// Every pointer must be a live device buffer on GPU `device`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn trace_sb_chains(
    out_tris: u64,
    tx_positions: u64,
    node_bounds: u64,
    node_meta: u64,
    tri_v0: u64,
    tri_e1: u64,
    tri_e2: u64,
    num_tx: usize,
    num_rays_padded: usize,
    num_rays_logical: i32,
    num_nodes: usize,
    num_tris: usize,
    max_depth: i32,
    device: usize,
    stream: u64,
) -> Result<()> {
    if num_tx == 0 {
        return Ok(());
    }
    let blocks = check(num_rays_padded, num_nodes, num_tris)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let inv_num_rays = 1.0f32 / (num_rays_logical.max(1) as f32);

    let _ = unsafe {
        sb_kernel::trace_sb_chains(
            ptr::<i32>(out_tris),
            ptr::<f32>(tx_positions),
            ptr::<f32>(node_bounds),
            ptr::<i32>(node_meta),
            ptr::<f32>(tri_v0),
            ptr::<f32>(tri_e1),
            ptr::<f32>(tri_e2),
            inv_num_rays,
            dynamic_count(num_rays_logical)?,
            num_rays_padded as i32,
            dynamic_count(max_depth)?,
        )
        .grid((blocks, num_tx as u32, 1))
        .generics(vec![BLOCK.to_string()])
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("path_solvers trace_sb_chains launch failed: {e:?}")))?;
    Ok(())
}

/// Every kernel this module launches, for filling the shipped kernel cache.
pub(crate) fn variants() -> Vec<Variant> {
    vec![Variant {
        ast: sb_kernel::__module_ast_self,
        module: "sb_kernel",
        function: "trace_sb_chains",
        generics: vec![BLOCK.to_string()],
        params: Vec::new(),
        scalars: vec![
            "num_rays_padded",
            "out_tris",
            "tx_positions",
            "node_bounds",
            "node_meta",
            "tri_v0",
            "tri_e1",
            "tri_e2",
        ],
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_variants_count() {
        assert_eq!(variants().len(), 1);
    }
}

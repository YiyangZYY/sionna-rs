//! Launching the PHY-abstraction BLER lookup kernel on PyTorch's memory and stream.

mod bler;

use crate::cuda::BLOCK;
use crate::cuda::borrow::context_and_stream;
use crate::cuda::kernel_cache::{Variant, dynamic_count};
use crate::sys::phy_abstraction::{BlerGrid, BlerTableShape};
use crate::{Error, Result};
use bler::bler_kernel;
use cutile::cuda_async::device_buffer::DevicePointer;
use cutile::prelude::*;

fn ptr<T>(p: u64) -> DevicePointer<T> {
    // SAFETY: address only; the caller guarantees live device memory.
    unsafe { DevicePointer::from_cu_deviceptr(p) }
}

fn check(n: usize) -> Result<u32> {
    if n == 0 || !n.is_multiple_of(BLOCK) {
        return Err(Error::Invalid(format!(
            "samples must be a positive multiple of {BLOCK}, got {n}"
        )));
    }
    Ok((n / BLOCK) as u32)
}

/// Queues the fused `phy_get_bler` kernel on `stream`.
///
/// # Safety
/// Every pointer must be a live device buffer on GPU `device` of the sizes
/// documented in `../ops.rs`, kept alive until the stream finishes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn phy_get_bler(
    out_cbler: u64,
    out_tbler: u64,
    mcs_index: u64,
    mcs_table_index: u64,
    mcs_category: u64,
    cb_size: u64,
    num_cb: u64,
    sinr_eff: u64,
    bler_table: u64,
    n: usize,
    table_shape: BlerTableShape,
    grid: BlerGrid,
    device: usize,
    stream: u64,
) -> Result<()> {
    let blocks = check(n)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;

    // SAFETY: forwarded from the caller; ordered by `stream`.
    let _ = unsafe {
        bler_kernel::phy_get_bler(
            ptr::<f32>(out_cbler),
            ptr::<f32>(out_tbler),
            ptr::<i32>(mcs_index),
            ptr::<i32>(mcs_table_index),
            ptr::<i32>(mcs_category),
            ptr::<i32>(cb_size),
            ptr::<i32>(num_cb),
            ptr::<f32>(sinr_eff),
            ptr::<f32>(bler_table),
            dynamic_count(table_shape.num_cat)?,
            dynamic_count(table_shape.num_tables)?,
            dynamic_count(table_shape.num_mcs)?,
            dynamic_count(table_shape.num_cbs)?,
            dynamic_count(table_shape.num_snr)?,
            grid.snr_min as f32,
            (1.0 / grid.snr_delta) as f32,
            grid.cbs_min as f32,
            (1.0 / grid.cbs_delta) as f32,
        )
        .grid((blocks, 1, 1))
        .generics(vec![BLOCK.to_string()])
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("phy_get_bler launch failed: {e:?}")))?;
    Ok(())
}

/// Every kernel this module launches, for filling the shipped kernel cache.
pub(crate) fn variants() -> Vec<Variant> {
    vec![Variant {
        ast: bler_kernel::__module_ast_self,
        module: "bler_kernel",
        function: "phy_get_bler",
        generics: vec![BLOCK.to_string()],
        params: Vec::new(),
        scalars: vec![
            "out_cbler",
            "out_tbler",
            "mcs_index",
            "mcs_table_index",
            "mcs_category",
            "cb_size",
            "num_cb",
            "sinr_eff",
            "bler_table",
        ],
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_need_padded_rows() {
        assert!(check(BLOCK).is_ok());
        assert!(check(3 * BLOCK).is_ok());
        for n in [0, BLOCK + 1] {
            assert!(matches!(check(n), Err(Error::Invalid(_))), "{n}");
        }
    }

    #[test]
    fn shipped_variants_are_nonempty() {
        assert_eq!(variants().len(), 1);
    }
}

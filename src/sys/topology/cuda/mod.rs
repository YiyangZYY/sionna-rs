//! Launching the hexagonal-grid wraparound kernel on PyTorch's memory and stream.

mod wraparound;

use crate::cuda::BLOCK;
use crate::cuda::borrow::context_and_stream;
use crate::cuda::kernel_cache::{Variant, dynamic_count};
use crate::{Error, Result};
use cutile::cuda_async::device_buffer::DevicePointer;
use cutile::prelude::*;
use wraparound::wraparound_kernel;

fn ptr<T>(p: u64) -> DevicePointer<T> {
    // SAFETY: address only; the caller guarantees live device memory.
    unsafe { DevicePointer::from_cu_deviceptr(p) }
}

fn check(num_ut: usize, num_bs: usize) -> Result<u32> {
    if num_ut == 0 || !num_ut.is_multiple_of(BLOCK) {
        return Err(Error::Invalid(format!(
            "num_ut must be a positive multiple of {BLOCK}, got {num_ut}"
        )));
    }
    if num_bs == 0 {
        return Err(Error::Invalid("num_bs must be at least 1".into()));
    }
    Ok((num_ut / BLOCK) as u32)
}

/// Queues the fused `hex_wraparound` kernel on `stream`.
///
/// # Safety
/// Every pointer must be a live `f32` device buffer on GPU `device` of the
/// sizes documented in `../ops.rs`, kept alive until the stream finishes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn hex_wraparound(
    out_dist: u64,
    out_pos: u64,
    ut_xy: u64,
    bs_xy: u64,
    mirror_offsets: u64,
    num_ut: usize,
    num_bs: usize,
    device: usize,
    stream: u64,
) -> Result<()> {
    let blocks = check(num_ut, num_bs)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;

    // SAFETY: forwarded from the caller; ordered by `stream`.
    let _ = unsafe {
        wraparound_kernel::hex_wraparound(
            ptr::<f32>(out_dist),
            ptr::<f32>(out_pos),
            ptr::<f32>(ut_xy),
            ptr::<f32>(bs_xy),
            ptr::<f32>(mirror_offsets),
            dynamic_count(num_bs)?,
        )
        .grid((blocks, 1, 1))
        .generics(vec![BLOCK.to_string()])
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("hex_wraparound launch failed: {e:?}")))?;
    Ok(())
}

/// Every kernel this module launches, for filling the shipped kernel cache.
pub(crate) fn variants() -> Vec<Variant> {
    vec![Variant {
        ast: wraparound_kernel::__module_ast_self,
        module: "wraparound_kernel",
        function: "hex_wraparound",
        generics: vec![BLOCK.to_string()],
        params: Vec::new(),
        scalars: vec!["out_dist", "out_pos", "ut_xy", "bs_xy", "mirror_offsets"],
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_need_padded_uts_and_positive_bs() {
        assert!(check(BLOCK, 7).is_ok());
        assert!(check(2 * BLOCK, 19).is_ok());
        assert!(matches!(check(0, 7), Err(Error::Invalid(_))));
        assert!(matches!(check(BLOCK + 1, 7), Err(Error::Invalid(_))));
        assert!(matches!(check(BLOCK, 0), Err(Error::Invalid(_))));
    }

    #[test]
    fn shipped_variants_are_nonempty() {
        assert_eq!(variants().len(), 1);
    }
}

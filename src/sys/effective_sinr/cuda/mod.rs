//! Launching the EESM kernel on PyTorch's memory and stream.
//!
//! Layouts are those in the header of `../ops.rs`; `rows` (the flattened batch
//! size) must be a positive multiple of [`BLOCK`] (the caller pads).

mod eesm;

use crate::{Error, Result};
use cutile::cuda_async::device_buffer::DevicePointer;
use cutile::prelude::*;

use crate::cuda::BLOCK;
use crate::cuda::borrow::context_and_stream;
use crate::cuda::kernel_cache::{Variant, dynamic_count};
use eesm::eesm_kernel;

fn ptr<T>(p: u64) -> DevicePointer<T> {
    // SAFETY: address only; the caller guarantees live device memory.
    unsafe { DevicePointer::from_cu_deviceptr(p) }
}

fn gens(parts: &[usize]) -> Vec<String> {
    parts.iter().map(usize::to_string).collect()
}

/// Vector tile width along `num_re` per block (coalesced load + block reduction).
const RE_TILE: usize = 256;

fn check(rows: usize, num_re: usize) -> Result<u32> {
    if rows == 0 || !rows.is_multiple_of(BLOCK) {
        return Err(Error::Invalid(format!(
            "batch rows must be a positive multiple of {BLOCK}, got {rows}"
        )));
    }
    let largest = rows.saturating_mul(num_re.max(1));
    if largest > i32::MAX as usize {
        return Err(Error::Unsupported(format!(
            "eesm buffer size ({largest}) overflows 32-bit offsets"
        )));
    }
    Ok(rows as u32)
}

/// Queues the EESM kernel on `stream`.
///
/// # Safety
/// All pointers must be live `f32` device buffers on GPU `device` of the sizes
/// in `../ops.rs`, kept alive by the caller until the stream has run the kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn eesm(
    sinr_eff: u64,
    sinr: u64,
    beta: u64,
    rows: usize,
    num_re: usize,
    sinr_eff_min: f32,
    sinr_eff_max: f32,
    device: usize,
    stream: u64,
) -> Result<()> {
    let row_blocks = check(rows, num_re)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    // SAFETY: completion is ordered by the stream; memory is guaranteed by caller.
    let _ = unsafe {
        eesm_kernel::eesm(
            ptr::<f32>(sinr_eff),
            ptr::<f32>(sinr),
            ptr::<f32>(beta),
            dynamic_count(num_re)?,
            sinr_eff_min,
            sinr_eff_max,
        )
        .grid((row_blocks, 1, 1))
        .generics(gens(&[RE_TILE]))
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("eesm launch failed: {e:?}")))?;
    Ok(())
}

/// Every EESM kernel variant, for filling the shipped kernel cache.
pub(crate) fn variants() -> Vec<Variant> {
    vec![Variant {
        ast: eesm_kernel::__module_ast_self,
        module: "eesm_kernel",
        function: "eesm",
        generics: gens(&[RE_TILE]),
        params: Vec::new(),
        scalars: vec!["sinr_eff", "sinr", "beta"],
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_need_padded_rows() {
        assert!(check(BLOCK, 14 * 52).is_ok());
        for rows in [0, BLOCK + 1] {
            assert!(matches!(check(rows, 16), Err(Error::Invalid(_))));
        }
        assert!(matches!(check(BLOCK, 1 << 28), Err(Error::Unsupported(_))));
    }

    #[test]
    fn shipped_variants_are_registered() {
        assert_eq!(variants().len(), 1);
    }
}

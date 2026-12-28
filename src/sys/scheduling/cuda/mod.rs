//! Launching the PF scheduling kernel on PyTorch's memory and stream.
//!
//! Layouts are those in the header of `../ops.rs`; `rows` (the flattened batch
//! size) must be a positive multiple of [`BLOCK`] (the caller pads).

mod pf;

use crate::{Error, Result};
use cutile::cuda_async::device_buffer::DevicePointer;
use cutile::prelude::*;

use crate::cuda::BLOCK;
use crate::cuda::borrow::context_and_stream;
use crate::cuda::kernel_cache::{Variant, dynamic_count};
use pf::pf_kernel;

fn ptr<T>(p: u64) -> DevicePointer<T> {
    // SAFETY: address only; the caller guarantees live device memory.
    unsafe { DevicePointer::from_cu_deviceptr(p) }
}

fn gens(parts: &[usize]) -> Vec<String> {
    parts.iter().map(usize::to_string).collect()
}

fn check(rows: usize, num_re: usize, num_ut: usize, num_streams: usize) -> Result<u32> {
    if rows == 0 || !rows.is_multiple_of(BLOCK) {
        return Err(Error::Invalid(format!(
            "batch rows must be a positive multiple of {BLOCK}, got {rows}"
        )));
    }
    let largest = rows
        .saturating_mul(num_re.max(1))
        .saturating_mul(num_ut.max(1))
        .saturating_mul(num_streams.max(1));
    if largest > i32::MAX as usize {
        return Err(Error::Unsupported(format!(
            "pf_schedule_sumimo buffer size ({largest}) overflows 32-bit offsets"
        )));
    }
    Ok((rows / BLOCK) as u32)
}

/// Queues the PF scheduling kernel on `stream`.
///
/// # Safety
/// All pointers must be live device buffers on GPU `device` of the sizes in
/// `../ops.rs` (`is_scheduled` is `u8`, all others `f32`), kept alive by the
/// caller until the stream has run the kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn pf_schedule_sumimo(
    is_scheduled: u64,
    rate_achieved_past_out: u64,
    pf_metric: u64,
    rate_last_slot: u64,
    rate_achievable_curr_slot: u64,
    rate_achieved_past_in: u64,
    rows: usize,
    num_re: usize,
    num_ut: usize,
    num_streams: usize,
    beta: f32,
    device: usize,
    stream: u64,
) -> Result<()> {
    let row_blocks = check(rows, num_re, num_ut, num_streams)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    // SAFETY: completion is ordered by the stream; memory is guaranteed by caller.
    let _ = unsafe {
        pf_kernel::schedule(
            ptr::<u8>(is_scheduled),
            ptr::<f32>(rate_achieved_past_out),
            ptr::<f32>(pf_metric),
            ptr::<f32>(rate_last_slot),
            ptr::<f32>(rate_achievable_curr_slot),
            ptr::<f32>(rate_achieved_past_in),
            dynamic_count(num_re)?,
            dynamic_count(num_ut)?,
            dynamic_count(num_streams)?,
            beta,
        )
        .grid((row_blocks, num_re.max(1) as u32, 1))
        .generics(gens(&[BLOCK]))
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("pf_schedule_sumimo launch failed: {e:?}")))?;
    Ok(())
}

/// Every PF scheduling kernel variant, for filling the shipped kernel cache.
pub(crate) fn variants() -> Vec<Variant> {
    vec![Variant {
        ast: pf_kernel::__module_ast_self,
        module: "pf_kernel",
        function: "schedule",
        generics: gens(&[BLOCK]),
        params: Vec::new(),
        scalars: vec![
            "is_scheduled",
            "rate_achieved_past_out",
            "pf_metric",
            "rate_last_slot",
            "rate_achievable_curr_slot",
            "rate_achieved_past_in",
        ],
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_need_padded_rows() {
        assert!(check(BLOCK, 14 * 52, 4, 2).is_ok());
        for rows in [0, BLOCK + 1] {
            assert!(matches!(check(rows, 4, 2, 1), Err(Error::Invalid(_))));
        }
        assert!(matches!(
            check(BLOCK, 1 << 20, 64, 4),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn shipped_variants_are_registered() {
        assert_eq!(variants().len(), 1);
    }
}

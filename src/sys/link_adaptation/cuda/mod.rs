//! Launching the link adaptation CUDA kernels on PyTorch's memory and stream.

mod la;

use crate::{Error, Result};
use cutile::cuda_async::device_buffer::DevicePointer;
use cutile::prelude::*;

use crate::cuda::BLOCK;
use crate::cuda::borrow::context_and_stream;
use crate::cuda::kernel_cache::Variant;
use la::la_kernel;

fn ptr<T>(p: u64) -> DevicePointer<T> {
    // SAFETY: address only; caller guarantees live device memory.
    unsafe { DevicePointer::from_cu_deviceptr(p) }
}

fn gens(parts: &[usize]) -> Vec<String> {
    parts.iter().map(usize::to_string).collect()
}

fn check_rows(rows: usize) -> Result<u32> {
    if rows == 0 || !rows.is_multiple_of(BLOCK) {
        return Err(Error::Invalid(format!(
            "rows must be a positive multiple of {BLOCK}, got {rows}"
        )));
    }
    Ok((rows / BLOCK) as u32)
}

/// Queues the fused OLLA state update kernel on `stream`.
///
/// # Safety
/// All pointers must be valid device buffers of length `rows` on GPU `device`
/// (`f32` except `harq_feedback` which is `i32`).
#[allow(clippy::too_many_arguments)]
pub unsafe fn olla_update(
    out_offset: u64,
    out_sinr_eff_db_last: u64,
    out_sinr_eff_lin: u64,
    offset: u64,
    harq_feedback: u64,
    sinr_eff: u64,
    sinr_eff_db_last: u64,
    rows: usize,
    delta_up: f32,
    delta_down: f32,
    offset_min: f32,
    offset_max: f32,
    device: usize,
    stream: u64,
) -> Result<()> {
    let row_blocks = check_rows(rows)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    // SAFETY: forwarded from caller; stream orders execution.
    let _ = unsafe {
        la_kernel::olla_update(
            ptr::<f32>(out_offset),
            ptr::<f32>(out_sinr_eff_db_last),
            ptr::<f32>(out_sinr_eff_lin),
            ptr::<f32>(offset),
            ptr::<i32>(harq_feedback),
            ptr::<f32>(sinr_eff),
            ptr::<f32>(sinr_eff_db_last),
            delta_up,
            delta_down,
            offset_min,
            offset_max,
        )
        .grid((row_blocks, 1, 1))
        .generics(gens(&[BLOCK]))
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("olla_update launch failed: {e:?}")))?;
    Ok(())
}

/// Queues the fused ILLA MCS selection kernel on `stream`.
///
/// # Safety
/// `tbler_per_mcs` is `[rows, num_mcs]` `f32`; `num_allocated_re`, `out_mcs`,
/// and `out_lowest_mcs` are `[rows]` `i32` on GPU `device`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn illa_select(
    out_mcs: u64,
    out_lowest_mcs: u64,
    tbler_per_mcs: u64,
    num_allocated_re: u64,
    rows: usize,
    num_mcs: usize,
    bler_target: f32,
    fill_mcs_value: i32,
    device: usize,
    stream: u64,
) -> Result<()> {
    let row_blocks = check_rows(rows)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    // SAFETY: forwarded from caller; stream orders execution.
    let _ = unsafe {
        la_kernel::illa_select(
            ptr::<i32>(out_mcs),
            ptr::<i32>(out_lowest_mcs),
            ptr::<f32>(tbler_per_mcs),
            ptr::<i32>(num_allocated_re),
            num_mcs as i32,
            bler_target,
            fill_mcs_value,
        )
        .grid((row_blocks, 1, 1))
        .generics(gens(&[BLOCK]))
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("illa_select launch failed: {e:?}")))?;
    Ok(())
}

/// Every link adaptation kernel variant for the pre-built kernel cache.
pub(crate) fn variants() -> Vec<Variant> {
    vec![
        Variant {
            ast: la_kernel::__module_ast_self,
            module: "la_kernel",
            function: "olla_update",
            generics: gens(&[BLOCK]),
            params: Vec::new(),
            scalars: vec![
                "out_offset",
                "out_sinr_eff_db_last",
                "out_sinr_eff_lin",
                "offset",
                "harq_feedback",
                "sinr_eff",
                "sinr_eff_db_last",
            ],
        },
        Variant {
            ast: la_kernel::__module_ast_self,
            module: "la_kernel",
            function: "illa_select",
            generics: gens(&[BLOCK]),
            params: Vec::new(),
            scalars: vec![
                "out_mcs",
                "out_lowest_mcs",
                "tbler_per_mcs",
                "num_allocated_re",
            ],
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_need_padded_rows() {
        assert!(check_rows(BLOCK).is_ok());
        assert!(matches!(check_rows(0), Err(Error::Invalid(_))));
        assert!(matches!(check_rows(BLOCK + 1), Err(Error::Invalid(_))));
    }

    #[test]
    fn shipped_variants_count() {
        assert_eq!(variants().len(), 2);
    }
}

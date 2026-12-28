//! Launching the geometry SIR/SINR kernel on PyTorch's memory and stream.

mod metrics;

use crate::cuda::BLOCK;
use crate::cuda::borrow::context_and_stream;
use crate::cuda::kernel_cache::{Variant, dynamic_count};
use crate::{Error, Result};
use cutile::cuda_async::device_buffer::DevicePointer;
use cutile::prelude::*;
use metrics::metrics_kernel;

fn ptr<T>(p: u64) -> DevicePointer<T> {
    // SAFETY: address only; the caller guarantees live device memory.
    unsafe { DevicePointer::from_cu_deviceptr(p) }
}

fn check(n: usize, num_bs: usize) -> Result<u32> {
    if n == 0 || !n.is_multiple_of(BLOCK) {
        return Err(Error::Invalid(format!(
            "samples must be a positive multiple of {BLOCK}, got {n}"
        )));
    }
    if num_bs == 0 {
        return Err(Error::Invalid("num_bs must be at least 1".into()));
    }
    Ok((n / BLOCK) as u32)
}

/// Queues the fused `geometry_sinr` kernel on `stream`.
///
/// Pass `noise_power_dbm = 0` for SIR (no thermal noise).
///
/// # Safety
/// Every non-null pointer must be a live device buffer on GPU `device` of the
/// sizes documented in `../ops.rs`, kept alive until the stream finishes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn geometry_sinr(
    out_serving: u64,
    out_sinr_db: u64,
    rx_power_dbm: u64,
    noise_power_dbm: u64,
    n: usize,
    num_bs: usize,
    device: usize,
    stream: u64,
) -> Result<()> {
    let blocks = check(n, num_bs)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let has_noise = usize::from(noise_power_dbm != 0);
    // When HAS_NOISE == 0 the pointer is never dereferenced; pass a valid address anyway.
    let noise_ptr = if noise_power_dbm != 0 {
        noise_power_dbm
    } else {
        rx_power_dbm
    };

    // SAFETY: forwarded from the caller; ordered by `stream`.
    let _ = unsafe {
        metrics_kernel::geometry_sinr(
            ptr::<i32>(out_serving),
            ptr::<f32>(out_sinr_db),
            ptr::<f32>(rx_power_dbm),
            ptr::<f32>(noise_ptr),
            dynamic_count(num_bs)?,
        )
        .grid((blocks, 1, 1))
        .generics(vec![BLOCK.to_string(), has_noise.to_string()])
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("geometry_sinr launch failed: {e:?}")))?;
    Ok(())
}

/// Every kernel this module launches, for filling the shipped kernel cache.
pub(crate) fn variants() -> Vec<Variant> {
    [0usize, 1]
        .into_iter()
        .map(|has_noise| Variant {
            ast: metrics_kernel::__module_ast_self,
            module: "metrics_kernel",
            function: "geometry_sinr",
            generics: vec![BLOCK.to_string(), has_noise.to_string()],
            params: Vec::new(),
            scalars: vec![
                "out_serving",
                "out_sinr_db",
                "rx_power_dbm",
                "noise_power_dbm",
            ],
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_need_padded_rows_and_positive_bs() {
        assert!(check(BLOCK, 1).is_ok());
        assert!(check(2 * BLOCK, 19).is_ok());
        assert!(matches!(check(0, 3), Err(Error::Invalid(_))));
        assert!(matches!(check(BLOCK + 1, 3), Err(Error::Invalid(_))));
        assert!(matches!(check(BLOCK, 0), Err(Error::Invalid(_))));
    }

    #[test]
    fn shipped_variants_cover_sir_and_sinr() {
        assert_eq!(variants().len(), 2);
    }
}

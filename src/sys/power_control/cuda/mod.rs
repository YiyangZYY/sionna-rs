//! Launching the power control CUDA kernels on PyTorch's memory and stream.

mod downlink;
mod uplink;

use crate::{Error, Result};
use cutile::cuda_async::device_buffer::DevicePointer;
use cutile::prelude::*;

use crate::cuda::BLOCK;
use crate::cuda::borrow::context_and_stream;
use crate::cuda::kernel_cache::{Variant, dynamic_count};
use downlink::downlink_kernel;
use uplink::uplink_kernel;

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

/// Queues the open-loop uplink power control kernel on `stream`.
///
/// # Safety
/// All pointers must be valid `f32` device buffers of length `rows` on GPU `device`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn ul_open_loop_pc(
    out_tx_power: u64,
    pathloss: u64,
    num_rb: u64,
    alpha: u64,
    p0_dbm: u64,
    ut_max_power_dbm: u64,
    rows: usize,
    device: usize,
    stream: u64,
) -> Result<()> {
    let row_blocks = check_rows(rows)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    // SAFETY: forwarded from caller; stream orders execution.
    let _ = unsafe {
        uplink_kernel::ul_open_loop_pc(
            ptr::<f32>(out_tx_power),
            ptr::<f32>(pathloss),
            ptr::<f32>(num_rb),
            ptr::<f32>(alpha),
            ptr::<f32>(p0_dbm),
            ptr::<f32>(ut_max_power_dbm),
        )
        .grid((row_blocks, 1, 1))
        .generics(gens(&[BLOCK]))
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("ul_open_loop_pc launch failed: {e:?}")))?;
    Ok(())
}

/// Queues the alpha-fair downlink power control kernel on `stream`.
///
/// # Safety
/// All pointers must be valid `f32` device buffers on GPU `device`:
/// `[rows, num_ut]` for per-user buffers and `[rows]` for per-batch buffers.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dl_fair_pc(
    out_tx_power: u64,
    out_utility: u64,
    out_mu_inv: u64,
    pathloss: u64,
    i_plus_n: u64,
    num_re: u64,
    bs_max_power_dbm: u64,
    guar_ratio: u64,
    rows: usize,
    num_ut: usize,
    fairness: f32,
    device: usize,
    stream: u64,
) -> Result<()> {
    let row_blocks = check_rows(rows)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let fairness_zero = usize::from(fairness == 0.0);
    // SAFETY: forwarded from caller; stream orders execution.
    let _ = unsafe {
        downlink_kernel::dl_fair_pc(
            ptr::<f32>(out_tx_power),
            ptr::<f32>(out_utility),
            ptr::<f32>(out_mu_inv),
            ptr::<f32>(pathloss),
            ptr::<f32>(i_plus_n),
            ptr::<f32>(num_re),
            ptr::<f32>(bs_max_power_dbm),
            ptr::<f32>(guar_ratio),
            dynamic_count(num_ut)?,
            fairness,
        )
        .grid((row_blocks, 1, 1))
        .generics(gens(&[BLOCK, fairness_zero]))
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("dl_fair_pc launch failed: {e:?}")))?;
    Ok(())
}

/// Every power control kernel variant for the pre-built kernel cache.
pub(crate) fn variants() -> Vec<Variant> {
    let mut out = vec![Variant {
        ast: uplink_kernel::__module_ast_self,
        module: "uplink_kernel",
        function: "ul_open_loop_pc",
        generics: gens(&[BLOCK]),
        params: Vec::new(),
        scalars: vec![
            "out_tx_power",
            "pathloss",
            "num_rb",
            "alpha",
            "p0_dbm",
            "ut_max_power_dbm",
        ],
    }];
    for fairness_zero in [0usize, 1] {
        out.push(Variant {
            ast: downlink_kernel::__module_ast_self,
            module: "downlink_kernel",
            function: "dl_fair_pc",
            generics: gens(&[BLOCK, fairness_zero]),
            params: Vec::new(),
            scalars: vec![
                "out_tx_power",
                "out_utility",
                "out_mu_inv",
                "pathloss",
                "i_plus_n",
                "num_re",
                "bs_max_power_dbm",
                "guar_ratio",
            ],
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_need_padded_rows() {
        assert!(check_rows(BLOCK).is_ok());
        assert!(check_rows(2 * BLOCK).is_ok());
        assert!(matches!(check_rows(0), Err(Error::Invalid(_))));
        assert!(matches!(check_rows(BLOCK + 1), Err(Error::Invalid(_))));
    }

    #[test]
    fn shipped_variants_count() {
        assert_eq!(variants().len(), 3);
    }
}

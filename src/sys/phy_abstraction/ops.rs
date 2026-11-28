//! The PHY-abstraction BLER lookup operation on raw buffers.
//!
//! On CPU it runs the reference [`super::phy_get_bler_sample`] across the batch
//! with rayon; on a GPU, the fused kernel in `cuda/`.
//!
//! Layouts (all contiguous on `device`):
//! - `out_cbler`, `out_tbler`, `sinr_eff`: `[n]` of `T` (`f32` or `f64`);
//! - `mcs_index`, `mcs_table_index`, `mcs_category`, `cb_size`, `num_cb`: `[n]` of `i32`;
//! - `bler_table`: `[num_cat, num_tables, num_mcs, num_cbs, num_snr]` of `T`.

use super::{BlerGrid, BlerTableShape, phy_get_bler_sample};
use crate::{Device, Error, Real, Result};
use rayon::prelude::*;

/// Samples per rayon task on CPU.
const CPU_CHUNK: usize = 512;

fn check_args(table_shape: BlerTableShape, grid: BlerGrid) -> Result<()> {
    if table_shape.is_empty() {
        return Err(Error::Invalid(
            "bler_table_interp dimensions must all be positive".into(),
        ));
    }
    if !(grid.snr_delta > 0.0 && grid.snr_delta.is_finite()) {
        return Err(Error::Invalid(format!(
            "snr_delta must be finite and positive, got {}",
            grid.snr_delta
        )));
    }
    if !(grid.cbs_delta > 0.0 && grid.cbs_delta.is_finite()) {
        return Err(Error::Invalid(format!(
            "cbs_delta must be finite and positive, got {}",
            grid.cbs_delta
        )));
    }
    Ok(())
}

/// Computes `(cbler, tbler)` for `n` samples, writing into `out_cbler` and `out_tbler`.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes in the module header,
/// and the outputs must not overlap the inputs.
#[allow(clippy::too_many_arguments)]
pub unsafe fn phy_get_bler<T: Real>(
    out_cbler: *mut T,
    out_tbler: *mut T,
    mcs_index: *const i32,
    mcs_table_index: *const i32,
    mcs_category: *const i32,
    cb_size: *const i32,
    num_cb: *const i32,
    sinr_eff: *const T,
    bler_table: *const T,
    n: usize,
    table_shape: BlerTableShape,
    grid: BlerGrid,
    device: Device,
) -> Result<()> {
    check_args(table_shape, grid)?;
    if n == 0 {
        return Ok(());
    }
    match device {
        Device::Cpu => {
            // SAFETY: the caller guarantees these sizes on the CPU.
            let (out_cbler, out_tbler, mcs_idx, tbl_idx, cat_idx, cbs, ncb, sinr, table) = unsafe {
                (
                    std::slice::from_raw_parts_mut(out_cbler, n),
                    std::slice::from_raw_parts_mut(out_tbler, n),
                    std::slice::from_raw_parts(mcs_index, n),
                    std::slice::from_raw_parts(mcs_table_index, n),
                    std::slice::from_raw_parts(mcs_category, n),
                    std::slice::from_raw_parts(cb_size, n),
                    std::slice::from_raw_parts(num_cb, n),
                    std::slice::from_raw_parts(sinr_eff, n),
                    std::slice::from_raw_parts(bler_table, table_shape.len()),
                )
            };
            out_cbler
                .par_chunks_mut(CPU_CHUNK)
                .zip(out_tbler.par_chunks_mut(CPU_CHUNK))
                .enumerate()
                .for_each(|(c, (cbler_chunk, tbler_chunk))| {
                    let base = c * CPU_CHUNK;
                    for j in 0..cbler_chunk.len() {
                        let k = base + j;
                        let (cb, tb, _) = phy_get_bler_sample(
                            mcs_idx[k],
                            tbl_idx[k],
                            cat_idx[k],
                            cbs[k],
                            ncb[k],
                            sinr[k].to_f64(),
                            table,
                            table_shape,
                            grid,
                            None,
                        );
                        cbler_chunk[j] = T::from_f64(cb);
                        tbler_chunk[j] = T::from_f64(tb);
                    }
                });
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>()?;
            #[cfg(feature = "cuda")]
            {
                // SAFETY: forwarded from the caller.
                unsafe {
                    super::cuda::phy_get_bler(
                        out_cbler as u64,
                        out_tbler as u64,
                        mcs_index as u64,
                        mcs_table_index as u64,
                        mcs_category as u64,
                        cb_size as u64,
                        num_cb as u64,
                        sinr_eff as u64,
                        bler_table as u64,
                        n,
                        table_shape,
                        grid,
                        index,
                        stream,
                    )
                }
            }
            #[cfg(not(feature = "cuda"))]
            unreachable!("check_cuda refuses every call without the cuda feature: {index} {stream}")
        }
    }
}

fn check_cuda<T: Real>() -> Result<()> {
    if !cfg!(feature = "cuda") {
        return Err(Error::Unsupported(
            "this build of sionna-rs has no CUDA kernels".into(),
        ));
    }
    if T::NAME != "float32" {
        return Err(Error::Unsupported(format!(
            "the GPU phy_get_bler kernel runs in float32 only, got {}",
            T::NAME
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_matches_reference_across_chunks() {
        let shape = BlerTableShape {
            num_cat: 2,
            num_tables: 1,
            num_mcs: 4,
            num_cbs: 3,
            num_snr: 6,
        };
        let grid = BlerGrid {
            snr_min: -5.0,
            snr_delta: 2.0,
            cbs_min: 24.0,
            cbs_delta: 100.0,
        };
        let table: Vec<f64> = (0..shape.len()).map(|i| ((i % 11) as f64) / 10.0).collect();

        let n = 2 * CPU_CHUNK + 17;
        let mcs_idx: Vec<i32> = (0..n).map(|i| (i % 4) as i32).collect();
        let tbl_idx: Vec<i32> = vec![1; n];
        let cat_idx: Vec<i32> = (0..n).map(|i| (i % 2) as i32).collect();
        let cbs: Vec<i32> = (0..n).map(|i| 24 + ((i * 37) % 300) as i32).collect();
        let ncb: Vec<i32> = (0..n).map(|i| 1 + (i % 5) as i32).collect();
        let sinr: Vec<f64> = (0..n)
            .map(|i| 10.0_f64.powf((-6.0 + (i % 14) as f64) / 10.0))
            .collect();

        let mut out_cbler = vec![0.0f64; n];
        let mut out_tbler = vec![0.0f64; n];
        unsafe {
            phy_get_bler(
                out_cbler.as_mut_ptr(),
                out_tbler.as_mut_ptr(),
                mcs_idx.as_ptr(),
                tbl_idx.as_ptr(),
                cat_idx.as_ptr(),
                cbs.as_ptr(),
                ncb.as_ptr(),
                sinr.as_ptr(),
                table.as_ptr(),
                n,
                shape,
                grid,
                Device::Cpu,
            )
        }
        .unwrap();

        for k in 0..n {
            let (cb, tb, _) = phy_get_bler_sample(
                mcs_idx[k], tbl_idx[k], cat_idx[k], cbs[k], ncb[k], sinr[k], &table, shape, grid,
                None,
            );
            assert_eq!(out_cbler[k], cb);
            assert_eq!(out_tbler[k], tb);
        }
    }

    #[test]
    fn empty_input_is_no_work() {
        let shape = BlerTableShape {
            num_cat: 1,
            num_tables: 1,
            num_mcs: 1,
            num_cbs: 1,
            num_snr: 1,
        };
        let grid = BlerGrid {
            snr_min: 0.0,
            snr_delta: 1.0,
            cbs_min: 24.0,
            cbs_delta: 100.0,
        };
        let table = [0.5f32];
        let mut out = [0.0f32; 0];
        unsafe {
            phy_get_bler(
                out.as_mut_ptr(),
                out.as_mut_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                table.as_ptr(),
                0,
                shape,
                grid,
                Device::Cpu,
            )
        }
        .unwrap();
    }

    #[test]
    fn gpu_refuses_float64_or_missing_cuda() {
        assert!(matches!(check_cuda::<f64>(), Err(Error::Unsupported(_))));
        assert_eq!(check_cuda::<f32>().is_ok(), cfg!(feature = "cuda"));
    }
}

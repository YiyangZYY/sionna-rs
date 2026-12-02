//! Fused serving-BS and geometry SIR/SINR operation on raw buffers.
//!
//! On CPU it runs [`super::geometry_sinr_sample`] across the batch with rayon;
//! on a GPU, the fused kernel in `cuda/`.
//!
//! Layouts (all contiguous on `device`):
//! - `out_serving`: `[n]` of `i32`;
//! - `out_sinr_db`: `[n]` of `T` (`f32` or `f64`);
//! - `rx_power_dbm`: `[n, num_bs]` of `T`;
//! - `noise_power_dbm`: `[n]` of `T`, or null for SIR (no thermal noise).

use super::geometry_sinr_sample;
use crate::{Device, Error, Real, Result};
use rayon::prelude::*;

/// Samples per rayon task on CPU.
const CPU_CHUNK: usize = 256;

/// Computes `(serving_idx, sir_or_sinr_db)` for `n` UTs across `num_bs` BSs.
///
/// Pass `noise_power_dbm = std::ptr::null()` for SIR (no thermal noise).
///
/// # Safety
/// Every non-null pointer must be valid on `device` for the sizes in the
/// module header, and the outputs must not overlap the inputs.
#[allow(clippy::too_many_arguments)]
pub unsafe fn geometry_sinr<T: Real>(
    out_serving: *mut i32,
    out_sinr_db: *mut T,
    rx_power_dbm: *const T,
    noise_power_dbm: *const T,
    n: usize,
    num_bs: usize,
    device: Device,
) -> Result<()> {
    if num_bs == 0 {
        return Err(Error::Invalid("num_bs must be at least 1".into()));
    }
    if n == 0 {
        return Ok(());
    }
    match device {
        Device::Cpu => {
            // SAFETY: the caller guarantees these sizes on the CPU.
            let (out_serving, out_sinr_db, rx) = unsafe {
                (
                    std::slice::from_raw_parts_mut(out_serving, n),
                    std::slice::from_raw_parts_mut(out_sinr_db, n),
                    std::slice::from_raw_parts(rx_power_dbm, n * num_bs),
                )
            };
            let noise = if noise_power_dbm.is_null() {
                None
            } else {
                // SAFETY: caller guarantees `[n]` when non-null.
                Some(unsafe { std::slice::from_raw_parts(noise_power_dbm, n) })
            };
            if n * num_bs < 131_072 {
                let mut row = vec![0.0f64; num_bs];
                for k in 0..n {
                    for (dst, src) in row.iter_mut().zip(&rx[k * num_bs..(k + 1) * num_bs]) {
                        *dst = src.to_f64();
                    }
                    let n_dbm = noise.map(|arr| arr[k].to_f64());
                    let (srv, val) = geometry_sinr_sample(&row, n_dbm);
                    out_serving[k] = srv;
                    out_sinr_db[k] = T::from_f64(val);
                }
            } else {
                out_serving
                    .par_chunks_mut(CPU_CHUNK)
                    .zip(out_sinr_db.par_chunks_mut(CPU_CHUNK))
                    .enumerate()
                    .for_each(|(c, (srv_chunk, sinr_chunk))| {
                        let base = c * CPU_CHUNK;
                        let mut row = vec![0.0f64; num_bs];
                        for j in 0..srv_chunk.len() {
                            let k = base + j;
                            for (dst, src) in row.iter_mut().zip(&rx[k * num_bs..(k + 1) * num_bs])
                            {
                                *dst = src.to_f64();
                            }
                            let n_dbm = noise.map(|arr| arr[k].to_f64());
                            let (srv, val) = geometry_sinr_sample(&row, n_dbm);
                            srv_chunk[j] = srv;
                            sinr_chunk[j] = T::from_f64(val);
                        }
                    });
            }
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>()?;
            #[cfg(feature = "cuda")]
            {
                // SAFETY: forwarded from the caller.
                unsafe {
                    super::cuda::geometry_sinr(
                        out_serving as u64,
                        out_sinr_db as u64,
                        rx_power_dbm as u64,
                        noise_power_dbm as u64,
                        n,
                        num_bs,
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
            "the GPU geometry_sinr kernel runs in float32 only, got {}",
            T::NAME
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_matches_reference_for_sir_and_sinr() {
        let num_bs = 7;
        let n = 2 * CPU_CHUNK + 13;
        let rx: Vec<f64> = (0..n * num_bs)
            .map(|i| -70.0 - ((i * 19) % 45) as f64 * 0.5)
            .collect();
        let noise: Vec<f64> = (0..n).map(|i| -105.0 + (i % 5) as f64).collect();

        for with_noise in [false, true] {
            let mut srv = vec![0i32; n];
            let mut sinr = vec![0.0f64; n];
            let noise_ptr = if with_noise {
                noise.as_ptr()
            } else {
                std::ptr::null()
            };
            unsafe {
                geometry_sinr(
                    srv.as_mut_ptr(),
                    sinr.as_mut_ptr(),
                    rx.as_ptr(),
                    noise_ptr,
                    n,
                    num_bs,
                    Device::Cpu,
                )
            }
            .unwrap();
            for k in 0..n {
                let n_opt = if with_noise { Some(noise[k]) } else { None };
                let (exp_srv, exp_val) =
                    geometry_sinr_sample(&rx[k * num_bs..(k + 1) * num_bs], n_opt);
                assert_eq!(srv[k], exp_srv);
                assert_eq!(sinr[k], exp_val);
            }
        }
    }

    #[test]
    fn empty_input_is_no_work() {
        let mut srv = [0i32; 0];
        let mut sinr = [0.0f32; 0];
        unsafe {
            geometry_sinr(
                srv.as_mut_ptr(),
                sinr.as_mut_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                4,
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

//! The EESM effective SINR operation.
//!
//! On CPU it runs the reference version (`eesm.rs`) across the batch with
//! rayon; on a GPU, the fused kernel in `cuda/`.
//!
//! All buffers are owned by the caller (PyTorch) and passed as raw pointers on
//! the tensors' device, laid out (row-major) as:
//! - `sinr_eff`: `[batch]`;
//! - `sinr`: `[batch, num_re]`;
//! - `beta`: `[batch]`.

use super::eesm_sample;
use crate::{Device, Error, Real, Result};
use rayon::prelude::*;

/// Rows per rayon task: enough work per task to hide scheduling cost.
const CPU_CHUNK: usize = 64;

/// The sizes of one EESM call.
#[derive(Clone, Copy, Debug)]
pub struct EesmShape {
    pub batch: usize,
    pub num_re: usize,
}

/// Computes EESM effective SINR for `shape.batch` rows, written into `sinr_eff`.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes in the module header,
/// and `sinr_eff` must not overlap the inputs.
#[allow(clippy::too_many_arguments)]
pub unsafe fn eesm<T: Real>(
    sinr_eff: *mut T,
    sinr: *const T,
    beta: *const T,
    shape: EesmShape,
    sinr_eff_min: f64,
    sinr_eff_max: f64,
    device: Device,
) -> Result<()> {
    let EesmShape { batch, num_re } = shape;
    if batch == 0 {
        return Ok(());
    }
    match device {
        Device::Cpu => {
            // SAFETY: the caller guarantees these sizes on the CPU.
            let (out, sinr, beta) = unsafe {
                (
                    std::slice::from_raw_parts_mut(sinr_eff, batch),
                    std::slice::from_raw_parts(sinr, batch * num_re),
                    std::slice::from_raw_parts(beta, batch),
                )
            };
            out.par_chunks_mut(CPU_CHUNK)
                .enumerate()
                .for_each(|(c, out_chunk)| {
                    let mut row = vec![0.0; num_re];
                    for (j, dst) in out_chunk.iter_mut().enumerate() {
                        let b = c * CPU_CHUNK + j;
                        for (d, src) in row.iter_mut().zip(&sinr[b * num_re..(b + 1) * num_re]) {
                            *d = src.to_f64();
                        }
                        let v = eesm_sample(&row, beta[b].to_f64(), sinr_eff_min, sinr_eff_max);
                        *dst = T::from_f64(v);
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
                    super::cuda::eesm(
                        sinr_eff as u64,
                        sinr as u64,
                        beta as u64,
                        batch,
                        num_re,
                        sinr_eff_min as f32,
                        sinr_eff_max as f32,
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
            "the GPU EESM kernel runs in float32 only, got {}",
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
        let batch = 2 * CPU_CHUNK + 13;
        let num_re = 12;
        let sinr: Vec<f64> = (0..batch * num_re)
            .map(|i| {
                if i % 5 == 0 {
                    0.0
                } else {
                    0.2 + (i % 11) as f64
                }
            })
            .collect();
        let beta: Vec<f64> = (0..batch).map(|b| 0.5 + 0.3 * (b % 7) as f64).collect();
        let mut out = vec![0.0f64; batch];

        // SAFETY: buffers match `EesmShape`.
        unsafe {
            eesm(
                out.as_mut_ptr(),
                sinr.as_ptr(),
                beta.as_ptr(),
                EesmShape { batch, num_re },
                1e-3,
                1e3,
                Device::Cpu,
            )
        }
        .unwrap();

        for b in 0..batch {
            let expected = eesm_sample(&sinr[b * num_re..(b + 1) * num_re], beta[b], 1e-3, 1e3);
            assert_eq!(out[b], expected);
        }
    }

    #[test]
    fn empty_batch_and_zero_re() {
        let mut out = vec![1.0f32; 4];
        let sinr = Vec::<f32>::new();
        let beta = [1.5f32; 4];
        // SAFETY: `num_re == 0` reads 0 elements from `sinr`.
        unsafe {
            eesm(
                out.as_mut_ptr(),
                sinr.as_ptr(),
                beta.as_ptr(),
                EesmShape {
                    batch: 4,
                    num_re: 0,
                },
                1e-3,
                1e3,
                Device::Cpu,
            )
        }
        .unwrap();
        assert_eq!(out, vec![0.0; 4]);

        // SAFETY: `batch == 0` is a no-op.
        unsafe {
            eesm(
                out.as_mut_ptr(),
                sinr.as_ptr(),
                beta.as_ptr(),
                EesmShape {
                    batch: 0,
                    num_re: 8,
                },
                1e-3,
                1e3,
                Device::Cpu,
            )
        }
        .unwrap();
    }

    #[test]
    fn gpu_check_enforces_feature_and_f32() {
        assert!(matches!(check_cuda::<f64>(), Err(Error::Unsupported(_))));
        assert_eq!(check_cuda::<f32>().is_ok(), cfg!(feature = "cuda"));
    }
}

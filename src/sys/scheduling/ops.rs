//! The proportional-fair SU-MIMO scheduler operation.
//!
//! On CPU it runs the reference version (`pf.rs`) across the batch with rayon;
//! on a GPU, the fused kernel in `cuda/`.
//!
//! All buffers are owned by the caller (PyTorch) and passed as raw pointers on
//! the tensors' device, laid out (row-major) as:
//! - `rate_last_slot`: `[batch, num_ut]`;
//! - `rate_achievable_curr_slot`: `[batch, num_ofdm_sym, num_subcarriers, num_ut]`;
//! - `rate_achieved_past_in`: `[batch, num_ut]`;
//! - `is_scheduled`: `[batch, num_ofdm_sym, num_subcarriers, num_ut, num_streams_per_ut]` (`u8` / bool);
//! - `rate_achieved_past_out`: `[batch, num_ut]`;
//! - `pf_metric`: `[batch, num_ofdm_sym, num_subcarriers, num_ut]`.

use super::pf_schedule_sumimo_sample;
use crate::{Device, Error, Real, Result};
use rayon::prelude::*;

/// The sizes of one PF scheduler call.
#[derive(Clone, Copy, Debug)]
pub struct PfShape {
    pub batch: usize,
    pub num_ofdm_sym: usize,
    pub num_subcarriers: usize,
    pub num_ut: usize,
    pub num_streams_per_ut: usize,
}

impl PfShape {
    fn check(self) -> Result<Self> {
        if self.num_ut == 0 {
            return Err(Error::Invalid("num_ut must be positive, got 0".into()));
        }
        Ok(self)
    }

    fn num_re(self) -> usize {
        self.num_ofdm_sym * self.num_subcarriers
    }
}

/// Runs proportional-fair SU-MIMO scheduling for `shape.batch` elements.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes in the module header,
/// and outputs must not overlap inputs.
#[allow(clippy::too_many_arguments)]
pub unsafe fn pf_schedule_sumimo<T: Real>(
    is_scheduled: *mut u8,
    rate_achieved_past_out: *mut T,
    pf_metric: *mut T,
    rate_last_slot: *const T,
    rate_achievable_curr_slot: *const T,
    rate_achieved_past_in: *const T,
    shape: PfShape,
    beta: f64,
    device: Device,
) -> Result<()> {
    let shape = shape.check()?;
    if shape.batch == 0 {
        return Ok(());
    }
    let num_re = shape.num_re();
    let num_ut = shape.num_ut;
    let num_streams = shape.num_streams_per_ut;

    match device {
        Device::Cpu => {
            let re_ut = num_re * num_ut;
            let sched_per_batch = re_ut * num_streams;
            // SAFETY: the caller guarantees these sizes on the CPU.
            let (is_sched, past_out, metric, last, curr, past_in) = unsafe {
                (
                    std::slice::from_raw_parts_mut(is_scheduled, shape.batch * sched_per_batch),
                    std::slice::from_raw_parts_mut(rate_achieved_past_out, shape.batch * num_ut),
                    std::slice::from_raw_parts_mut(pf_metric, shape.batch * re_ut),
                    std::slice::from_raw_parts(rate_last_slot, shape.batch * num_ut),
                    std::slice::from_raw_parts(rate_achievable_curr_slot, shape.batch * re_ut),
                    std::slice::from_raw_parts(rate_achieved_past_in, shape.batch * num_ut),
                )
            };

            if re_ut == 0 || sched_per_batch == 0 {
                let one_minus_beta = 1.0 - beta;
                past_out
                    .par_chunks_mut(num_ut)
                    .enumerate()
                    .for_each(|(b, past_out_b)| {
                        for (u, dst) in past_out_b.iter_mut().enumerate().take(num_ut) {
                            let idx = b * num_ut + u;
                            let v =
                                beta * past_in[idx].to_f64() + one_minus_beta * last[idx].to_f64();
                            *dst = T::from_f64(v);
                        }
                    });
                return Ok(());
            }

            past_out
                .par_chunks_mut(num_ut)
                .zip(metric.par_chunks_mut(re_ut))
                .zip(is_sched.par_chunks_mut(sched_per_batch))
                .enumerate()
                .for_each(|(b, ((past_out_b, metric_b), is_sched_b))| {
                    let last_b: Vec<f64> = last[b * num_ut..(b + 1) * num_ut]
                        .iter()
                        .map(|v| v.to_f64())
                        .collect();
                    let past_in_b: Vec<f64> = past_in[b * num_ut..(b + 1) * num_ut]
                        .iter()
                        .map(|v| v.to_f64())
                        .collect();
                    let curr_b: Vec<f64> = curr[b * re_ut..(b + 1) * re_ut]
                        .iter()
                        .map(|v| v.to_f64())
                        .collect();
                    let mut past_out_f64 = vec![0.0; num_ut];
                    let mut metric_f64 = vec![0.0; re_ut];

                    pf_schedule_sumimo_sample(
                        &last_b,
                        &curr_b,
                        &past_in_b,
                        beta,
                        shape.num_ofdm_sym,
                        shape.num_subcarriers,
                        num_ut,
                        num_streams,
                        is_sched_b,
                        &mut past_out_f64,
                        &mut metric_f64,
                    );

                    for (dst, &v) in past_out_b.iter_mut().zip(&past_out_f64) {
                        *dst = T::from_f64(v);
                    }
                    for (dst, &v) in metric_b.iter_mut().zip(&metric_f64) {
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
                    super::cuda::pf_schedule_sumimo(
                        is_scheduled as u64,
                        rate_achieved_past_out as u64,
                        pf_metric as u64,
                        rate_last_slot as u64,
                        rate_achievable_curr_slot as u64,
                        rate_achieved_past_in as u64,
                        shape.batch,
                        num_re,
                        num_ut,
                        num_streams,
                        beta as f32,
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
            "the GPU PF scheduler runs in float32 only, got {}",
            T::NAME
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_batched_matches_reference() {
        let shape = PfShape {
            batch: 5,
            num_ofdm_sym: 2,
            num_subcarriers: 3,
            num_ut: 4,
            num_streams_per_ut: 2,
        };
        let num_re = shape.num_re();
        let re_ut = num_re * shape.num_ut;
        let sched_n = re_ut * shape.num_streams_per_ut;

        let last: Vec<f64> = (0..shape.batch * shape.num_ut)
            .map(|i| 0.5 + (i % 7) as f64)
            .collect();
        let past_in: Vec<f64> = (0..shape.batch * shape.num_ut)
            .map(|i| 1.0 + 0.25 * (i % 5) as f64)
            .collect();
        let curr: Vec<f64> = (0..shape.batch * re_ut)
            .map(|i| ((i * 17 + 3) % 29) as f64 * 0.4)
            .collect();
        let beta = 0.9;

        let mut is_sched = vec![0u8; shape.batch * sched_n];
        let mut past_out = vec![0.0f64; shape.batch * shape.num_ut];
        let mut metric = vec![0.0f64; shape.batch * re_ut];

        // SAFETY: buffers match `shape`.
        unsafe {
            pf_schedule_sumimo(
                is_sched.as_mut_ptr(),
                past_out.as_mut_ptr(),
                metric.as_mut_ptr(),
                last.as_ptr(),
                curr.as_ptr(),
                past_in.as_ptr(),
                shape,
                beta,
                Device::Cpu,
            )
        }
        .unwrap();

        for b in 0..shape.batch {
            let mut ref_sched = vec![0u8; sched_n];
            let mut ref_past = vec![0.0f64; shape.num_ut];
            let mut ref_metric = vec![0.0f64; re_ut];
            pf_schedule_sumimo_sample(
                &last[b * shape.num_ut..(b + 1) * shape.num_ut],
                &curr[b * re_ut..(b + 1) * re_ut],
                &past_in[b * shape.num_ut..(b + 1) * shape.num_ut],
                beta,
                shape.num_ofdm_sym,
                shape.num_subcarriers,
                shape.num_ut,
                shape.num_streams_per_ut,
                &mut ref_sched,
                &mut ref_past,
                &mut ref_metric,
            );
            assert_eq!(is_sched[b * sched_n..(b + 1) * sched_n], ref_sched);
            assert_eq!(past_out[b * shape.num_ut..(b + 1) * shape.num_ut], ref_past);
            assert_eq!(metric[b * re_ut..(b + 1) * re_ut], ref_metric);
        }
    }

    #[test]
    fn empty_batch_is_noop() {
        let shape = PfShape {
            batch: 0,
            num_ofdm_sym: 2,
            num_subcarriers: 4,
            num_ut: 3,
            num_streams_per_ut: 1,
        };
        let mut sched = Vec::<u8>::new();
        let mut past = Vec::<f32>::new();
        let mut metric = Vec::<f32>::new();
        // SAFETY: zero-length buffers for batch == 0.
        unsafe {
            pf_schedule_sumimo(
                sched.as_mut_ptr(),
                past.as_mut_ptr(),
                metric.as_mut_ptr(),
                past.as_ptr(),
                metric.as_ptr(),
                past.as_ptr(),
                shape,
                0.98,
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

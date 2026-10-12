//! The polar decoding operations: SC, Fast-SCL and BP decoding of a batch of
//! codewords.
//!
//! On CPU each runs its reference version (`sc.rs`, `scl.rs`, `bp.rs`) on each
//! codeword, across the batch with rayon, in `f64` whatever the element type.
//! There are no GPU kernels yet: a GPU call is refused.
//!
//! All buffers are owned by the caller (PyTorch) and passed as raw pointers on
//! the tensors' device, laid out as:
//! - `llr`: `[batch, n]` channel logits;
//! - `frozen`: `[n]` `u8`, 1 where the bit of u is frozen, 0 where it carries
//!   information;
//! - SC: `u_hat`: `[batch, n]` the decided bits of u, as 0.0 and 1.0;
//! - SCL: `u_hat`: `[batch, list_size, n]` `u8`, each candidate's bits of u, and
//!   `pm`: `[batch, list_size]` their path metrics, best first;
//! - BP: `u_llr`: `[batch, n]` the logits of every bit of u.

use rayon::prelude::*;

use super::{bp, sc, scl};
use crate::{Device, Error, Real, Result};

/// The sizes of one decoding call.
#[derive(Clone, Copy, Debug)]
pub struct DecodeShape {
    pub batch: usize,
    pub n: usize, // codeword length, a power of two of at least 2
}

impl DecodeShape {
    fn check(self) -> Result<Self> {
        if !self.n.is_power_of_two() || self.n < 2 {
            return Err(Error::Invalid(format!(
                "the codeword length must be a power of two of at least 2, got {}",
                self.n
            )));
        }
        Ok(self)
    }
}

fn check_cuda<T: Real>(shape: DecodeShape) -> Result<()> {
    if !cfg!(feature = "cuda") {
        return Err(Error::Unsupported(
            "this build of sionna-rs has no CUDA kernels".into(),
        ));
    }
    if T::NAME != "float32" {
        return Err(Error::Unsupported(format!(
            "the GPU polar decoder runs in float32 only, got {}",
            T::NAME
        )));
    }
    if shape.n < 16 {
        return Err(Error::Unsupported(format!(
            "the GPU polar decoder takes power-of-two lengths >= 16, got {}",
            shape.n
        )));
    }
    Ok(())
}

/// SC-decodes `shape.batch` codewords.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes in the module header
/// (`work` is `4 * n * batch` floats on GPU, null on CPU), and `u_hat` must
/// not overlap the inputs.
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode_sc<T: Real>(
    u_hat: *mut T,
    llr: *const T,
    frozen: *const u8,
    work: *mut T,
    shape: DecodeShape,
    llr_max: f64,
    device: Device,
) -> Result<()> {
    let DecodeShape { batch, n } = shape.check()?;
    match device {
        Device::Cpu => {
            if batch == 0 {
                return Ok(()); // PyTorch's empty tensors may have null pointers
            }
            // SAFETY: the caller guarantees these sizes on the CPU.
            let (u_hat, llr, frozen) = unsafe {
                (
                    std::slice::from_raw_parts_mut(u_hat, batch * n),
                    std::slice::from_raw_parts(llr, batch * n),
                    frozen_mask(frozen, n),
                )
            };
            u_hat
                .par_chunks_mut(n)
                .zip(llr.par_chunks(n))
                .for_each(|(out, llr)| {
                    let mut bits = vec![0; n];
                    sc::decode(&widen(llr), &frozen, llr_max, &mut bits);
                    for (dst, &b) in out.iter_mut().zip(&bits) {
                        *dst = T::from_f64(f64::from(b));
                    }
                });
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>(shape)?;
            if batch == 0 {
                return Ok(());
            }
            if work.is_null() {
                return Err(Error::Invalid(
                    "the GPU SC decoder needs a work buffer".into(),
                ));
            }
            #[cfg(feature = "cuda")]
            {
                use super::cuda::{Launch, decode_sc as launch};
                // SAFETY: forwarded from the caller; `T` is `f32` (`check_cuda`).
                unsafe {
                    launch(
                        u_hat as u64,
                        llr as u64,
                        frozen as u64,
                        work as u64,
                        Launch { rows: batch, n },
                        llr_max as f32,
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

/// Fast-SCL-decodes `shape.batch` codewords into `list_size` candidates each.
///
/// # Safety
/// As for [`decode_sc`] (`tape` is `[tape_len, 8]` `i32` and `work` is
/// `(8 * list_size * n + n + 3 * list_size) * batch` floats on GPU; both null
/// on CPU).
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode_scl<T: Real>(
    u_hat: *mut u8,
    pm: *mut T,
    llr: *const T,
    frozen: *const u8,
    tape: *const i32,
    tape_len: usize,
    work: *mut T,
    shape: DecodeShape,
    list_size: usize,
    llr_max: f64,
    device: Device,
) -> Result<()> {
    let DecodeShape { batch, n } = shape.check()?;
    if list_size == 0 {
        return Err(Error::Invalid(
            "the list must hold at least one path".into(),
        ));
    }
    match device {
        Device::Cpu => {
            if batch == 0 {
                return Ok(()); // PyTorch's empty tensors may have null pointers
            }
            // SAFETY: the caller guarantees these sizes on the CPU.
            let (u_hat, pm, llr, frozen) = unsafe {
                (
                    std::slice::from_raw_parts_mut(u_hat, batch * list_size * n),
                    std::slice::from_raw_parts_mut(pm, batch * list_size),
                    std::slice::from_raw_parts(llr, batch * n),
                    frozen_mask(frozen, n),
                )
            };
            u_hat
                .par_chunks_mut(list_size * n)
                .zip(pm.par_chunks_mut(list_size))
                .zip(llr.par_chunks(n))
                .for_each(|((u_hat, pm), llr)| {
                    let mut metric = vec![0.0; list_size];
                    scl::decode(&widen(llr), &frozen, list_size, llr_max, u_hat, &mut metric);
                    for (dst, &m) in pm.iter_mut().zip(&metric) {
                        *dst = T::from_f64(m);
                    }
                });
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>(shape)?;
            if batch == 0 {
                return Ok(());
            }
            if tape.is_null() || work.is_null() {
                return Err(Error::Invalid(
                    "the GPU SCL decoder needs a tape and a work buffer".into(),
                ));
            }
            #[cfg(feature = "cuda")]
            {
                use super::cuda::{Launch, decode_scl as launch};
                // SAFETY: forwarded from the caller; `T` is `f32` (`check_cuda`).
                unsafe {
                    launch(
                        u_hat as u64,
                        pm as u64,
                        llr as u64,
                        tape as u64,
                        tape_len,
                        work as u64,
                        Launch { rows: batch, n },
                        list_size,
                        llr_max as f32,
                        index,
                        stream,
                    )
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (tape, tape_len, work, index, stream);
                unreachable!("check_cuda refuses every call without the cuda feature")
            }
        }
    }
}

/// BP-decodes `shape.batch` codewords with `num_iter` iterations.
///
/// # Safety
/// As for [`decode_sc`] (`work` is `(2 * log2(n) + 1) * n * batch` floats on
/// GPU, null on CPU).
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode_bp<T: Real>(
    u_llr: *mut T,
    llr: *const T,
    frozen: *const u8,
    work: *mut T,
    shape: DecodeShape,
    num_iter: usize,
    llr_max: f64,
    device: Device,
) -> Result<()> {
    let DecodeShape { batch, n } = shape.check()?;
    match device {
        Device::Cpu => {
            if batch == 0 {
                return Ok(()); // PyTorch's empty tensors may have null pointers
            }
            // SAFETY: the caller guarantees these sizes on the CPU.
            let (u_llr, llr, frozen) = unsafe {
                (
                    std::slice::from_raw_parts_mut(u_llr, batch * n),
                    std::slice::from_raw_parts(llr, batch * n),
                    frozen_mask(frozen, n),
                )
            };
            u_llr
                .par_chunks_mut(n)
                .zip(llr.par_chunks(n))
                .for_each(|(out, llr)| {
                    let mut x = vec![0.0; n];
                    bp::decode(&widen(llr), &frozen, num_iter, llr_max, &mut x);
                    for (dst, &v) in out.iter_mut().zip(&x) {
                        *dst = T::from_f64(v);
                    }
                });
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>(shape)?;
            if batch == 0 {
                return Ok(());
            }
            if work.is_null() {
                return Err(Error::Invalid(
                    "the GPU BP decoder needs a work buffer".into(),
                ));
            }
            #[cfg(feature = "cuda")]
            {
                use super::cuda::{Launch, decode_bp as launch};
                // SAFETY: forwarded from the caller; `T` is `f32` (`check_cuda`).
                unsafe {
                    launch(
                        u_llr as u64,
                        llr as u64,
                        frozen as u64,
                        work as u64,
                        Launch { rows: batch, n },
                        num_iter,
                        llr_max as f32,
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

/// The frozen mask from its `[n]` bytes.
///
/// # Safety
/// `frozen` must be valid for `n` bytes on the CPU.
unsafe fn frozen_mask(frozen: *const u8, n: usize) -> Vec<bool> {
    // SAFETY: forwarded from the caller.
    unsafe { std::slice::from_raw_parts(frozen, n) }
        .iter()
        .map(|&f| f != 0)
        .collect()
}

fn widen<T: Real>(xs: &[T]) -> Vec<f64> {
    xs.iter().map(|x| x.to_f64()).collect()
}

#[cfg(test)]
mod tests {
    use super::super::sc::tests::{frozen16, info_bits, logits};
    use super::*;

    fn mask() -> Vec<u8> {
        frozen16().iter().map(|&f| u8::from(f)).collect()
    }

    /// Two codewords: one clean, one noisy.
    fn batch() -> (Vec<f64>, Vec<u8>) {
        let frozen = frozen16();
        let (u0, u1) = (info_bits(&frozen, 1), info_bits(&frozen, 2));
        let noise = logits(&info_bits(&[false; 16], 9), 0.9);
        let noisy: Vec<f64> = logits(&u1, 1.0)
            .iter()
            .zip(&noise)
            .map(|(a, b)| a + b)
            .collect();
        ([logits(&u0, 3.0), noisy].concat(), [u0, u1].concat())
    }

    fn shape(batch: usize) -> DecodeShape {
        DecodeShape { batch, n: 16 }
    }

    #[test]
    fn each_codeword_is_decoded_on_its_own() {
        let (llr, _) = batch();
        let frozen = frozen16();
        let mut u = vec![0.0f64; 32];
        // SAFETY: every buffer has the sizes in the module header.
        unsafe {
            decode_sc(
                u.as_mut_ptr(),
                llr.as_ptr(),
                mask().as_ptr(),
                std::ptr::null_mut(),
                shape(2),
                30.0,
                Device::Cpu,
            )
        }
        .unwrap();
        for b in 0..2 {
            let mut alone = vec![0; 16];
            sc::decode(&llr[16 * b..][..16], &frozen, 30.0, &mut alone);
            let alone: Vec<f64> = alone.iter().map(|&x| f64::from(x)).collect();
            assert_eq!(u[16 * b..][..16], alone[..]);
        }

        let (mut lists, mut pm) = (vec![0u8; 2 * 4 * 16], vec![0.0f64; 8]);
        // SAFETY: as above.
        unsafe {
            decode_scl(
                lists.as_mut_ptr(),
                pm.as_mut_ptr(),
                llr.as_ptr(),
                mask().as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                shape(2),
                4,
                30.0,
                Device::Cpu,
            )
        }
        .unwrap();
        let (mut alone, mut pm_alone) = (vec![0; 64], vec![0.0; 4]);
        scl::decode(&llr[16..], &frozen, 4, 30.0, &mut alone, &mut pm_alone);
        assert_eq!(lists[64..], alone[..]);
        assert_eq!(pm[4..], pm_alone[..]);

        let mut x = vec![0.0f64; 32];
        // SAFETY: as above.
        unsafe {
            decode_bp(
                x.as_mut_ptr(),
                llr.as_ptr(),
                mask().as_ptr(),
                std::ptr::null_mut(),
                shape(2),
                4,
                19.3,
                Device::Cpu,
            )
        }
        .unwrap();
        let mut x_alone = vec![0.0; 16];
        bp::decode(&llr[16..], &frozen, 4, 19.3, &mut x_alone);
        assert_eq!(x[16..], x_alone[..]);
    }

    #[test]
    fn float32_is_float64_rounded_once() {
        let (llr, _) = batch();
        let llr32: Vec<f32> = llr.iter().map(|&v| v as f32).collect();
        let wide: Vec<f64> = llr32.iter().map(|&v| f64::from(v)).collect();
        let (mut x32, mut x64) = (vec![0.0f32; 32], vec![0.0f64; 32]);
        // SAFETY: every buffer has the sizes in the module header.
        unsafe {
            decode_bp(
                x32.as_mut_ptr(),
                llr32.as_ptr(),
                mask().as_ptr(),
                std::ptr::null_mut(),
                shape(2),
                4,
                19.3,
                Device::Cpu,
            )
            .unwrap();
            decode_bp(
                x64.as_mut_ptr(),
                wide.as_ptr(),
                mask().as_ptr(),
                std::ptr::null_mut(),
                shape(2),
                4,
                19.3,
                Device::Cpu,
            )
            .unwrap();
        }
        assert_eq!(x32, x64.iter().map(|&v| v as f32).collect::<Vec<_>>());
    }

    #[test]
    fn an_empty_batch_is_no_work() {
        let mut u: Vec<f64> = vec![];
        // SAFETY: empty buffers for an empty batch; `frozen` has n bytes.
        unsafe {
            decode_sc(
                u.as_mut_ptr(),
                [].as_ptr(),
                mask().as_ptr(),
                std::ptr::null_mut(),
                shape(0),
                30.0,
                Device::Cpu,
            )
        }
        .unwrap();
    }

    #[test]
    fn bad_sizes_and_gpus_are_refused() {
        let (mut u, llr) = (vec![0.0f64; 12], vec![0.0f64; 12]);
        // SAFETY: refused before any pointer is read.
        let r = unsafe {
            decode_sc(
                u.as_mut_ptr(),
                llr.as_ptr(),
                mask().as_ptr(),
                std::ptr::null_mut(),
                DecodeShape { batch: 1, n: 12 },
                30.0,
                Device::Cpu,
            )
        };
        assert!(matches!(r, Err(Error::Invalid(_))));
        let gpu = Device::Cuda {
            index: 0,
            stream: 0,
        };
        // SAFETY: as above.
        let r = unsafe {
            decode_bp(
                u.as_mut_ptr(),
                llr.as_ptr(),
                mask().as_ptr(),
                std::ptr::null_mut(),
                shape(0),
                1,
                19.3,
                gpu,
            )
        };
        assert!(matches!(r, Err(Error::Unsupported(_))));
        let (mut lists, mut pm) = (vec![0u8; 16], vec![0.0f64; 1]);
        // SAFETY: as above.
        let r = unsafe {
            decode_scl(
                lists.as_mut_ptr(),
                pm.as_mut_ptr(),
                llr.as_ptr(),
                mask().as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
                shape(1),
                0,
                30.0,
                Device::Cpu,
            )
        };
        assert!(matches!(r, Err(Error::Invalid(_))));
    }
}

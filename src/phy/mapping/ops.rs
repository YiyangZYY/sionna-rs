//! The demapper operation: LLRs from received symbols, and their gradients.
//!
//! On CPU it runs the reference version (`demap.rs`, `demap_grad.rs`) across
//! the batch with rayon; on a GPU, the fused kernels in `cuda/`.
//!
//! All buffers are owned by the caller (PyTorch) and passed as raw pointers on
//! the tensors' device, laid out as:
//! - `y`: `[n, 2]`, received symbols as (real, imaginary) pairs;
//! - `no`: `[n]`, the noise variance of each symbol, already clamped above 0;
//! - `points`: `[2^num_bits, 2]`, the constellation;
//! - `llr` and `grad_llr`: `[n, num_bits]`; `grad_y`: `[n, 2]`; `grad_no`: `[n]`.

use super::{Method, demap_grad_symbol, demap_symbol};
use crate::{Device, Error, Real, Result};
use rayon::prelude::*;

/// Symbols per rayon task: enough work per task to hide the scheduling cost.
const CPU_CHUNK: usize = 256;

/// The sizes of one demapper call.
#[derive(Clone, Copy, Debug)]
pub struct DemapShape {
    pub n: usize,        // symbols
    pub num_bits: usize, // bits per symbol; the constellation has 2^num_bits points
}

impl DemapShape {
    fn check(self) -> Result<Self> {
        if !(1..=16).contains(&self.num_bits) {
            return Err(Error::Invalid(format!(
                "num_bits_per_symbol must be in 1..=16, got {}",
                self.num_bits
            )));
        }
        Ok(self)
    }
}

/// LLRs for `shape.n` symbols, written into `llr`. On a GPU it returns as soon
/// as the kernel is queued on the stream.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes in the module header,
/// and `llr` must not overlap the inputs.
#[allow(clippy::too_many_arguments)]
pub unsafe fn demap<T: Real>(
    llr: *mut T,
    y: *const T,
    no: *const T,
    points: *const T,
    shape: DemapShape,
    method: Method,
    device: Device,
) -> Result<()> {
    let DemapShape { n, num_bits } = shape.check()?;
    match device {
        Device::Cpu => {
            // SAFETY: the caller guarantees these sizes on the CPU.
            let (llr, y, no, points) = unsafe {
                (
                    std::slice::from_raw_parts_mut(llr, n * num_bits),
                    std::slice::from_raw_parts(y, 2 * n),
                    std::slice::from_raw_parts(no, n),
                    std::slice::from_raw_parts(points, 2 << num_bits),
                )
            };
            let points = pairs(points);
            llr.par_chunks_mut(CPU_CHUNK * num_bits)
                .enumerate()
                .for_each(|(c, llr)| {
                    let mut out = vec![0.0; num_bits];
                    for (j, llr_k) in llr.chunks_mut(num_bits).enumerate() {
                        let k = c * CPU_CHUNK + j;
                        let yk = (y[2 * k].to_f64(), y[2 * k + 1].to_f64());
                        demap_symbol(yk, no[k].to_f64(), &points, method, &mut out);
                        for (dst, &v) in llr_k.iter_mut().zip(&out) {
                            *dst = T::from_f64(v);
                        }
                    }
                });
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>(num_bits)?;
            #[cfg(feature = "cuda")]
            {
                // SAFETY: forwarded from the caller.
                unsafe {
                    super::cuda::demap(
                        llr as u64,
                        y as u64,
                        no as u64,
                        points as u64,
                        n,
                        num_bits,
                        method == Method::MaxLog,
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

/// The gradients of `sum(grad_llr * llr)` with respect to `y` and `no`,
/// written into `grad_y` and `grad_no`.
///
/// # Safety
/// As for [`demap`]; the outputs must not overlap the inputs.
#[allow(clippy::too_many_arguments)]
pub unsafe fn demap_grad<T: Real>(
    grad_y: *mut T,
    grad_no: *mut T,
    grad_llr: *const T,
    y: *const T,
    no: *const T,
    points: *const T,
    shape: DemapShape,
    method: Method,
    device: Device,
) -> Result<()> {
    let DemapShape { n, num_bits } = shape.check()?;
    match device {
        Device::Cpu => {
            // SAFETY: the caller guarantees these sizes on the CPU.
            let (grad_y, grad_no, grad_llr, y, no, points) = unsafe {
                (
                    std::slice::from_raw_parts_mut(grad_y, 2 * n),
                    std::slice::from_raw_parts_mut(grad_no, n),
                    std::slice::from_raw_parts(grad_llr, n * num_bits),
                    std::slice::from_raw_parts(y, 2 * n),
                    std::slice::from_raw_parts(no, n),
                    std::slice::from_raw_parts(points, 2 << num_bits),
                )
            };
            let points = pairs(points);
            grad_y
                .par_chunks_mut(2 * CPU_CHUNK)
                .zip(grad_no.par_chunks_mut(CPU_CHUNK))
                .enumerate()
                .for_each(|(c, (grad_y, grad_no))| {
                    let mut g = vec![0.0; num_bits];
                    for (j, grad_no_k) in grad_no.iter_mut().enumerate() {
                        let k = c * CPU_CHUNK + j;
                        for (dst, src) in g.iter_mut().zip(&grad_llr[k * num_bits..]) {
                            *dst = src.to_f64();
                        }
                        let yk = (y[2 * k].to_f64(), y[2 * k + 1].to_f64());
                        let ((gr, gi), gno) =
                            demap_grad_symbol(&g, yk, no[k].to_f64(), &points, method);
                        grad_y[2 * j] = T::from_f64(gr);
                        grad_y[2 * j + 1] = T::from_f64(gi);
                        *grad_no_k = T::from_f64(gno);
                    }
                });
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>(num_bits)?;
            #[cfg(feature = "cuda")]
            {
                // SAFETY: forwarded from the caller.
                unsafe {
                    super::cuda::demap_grad(
                        grad_y as u64,
                        grad_no as u64,
                        grad_llr as u64,
                        y as u64,
                        no as u64,
                        points as u64,
                        n,
                        num_bits,
                        method == Method::MaxLog,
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

/// The constellation as (real, imaginary) pairs in `f64`.
fn pairs<T: Real>(flat: &[T]) -> Vec<(f64, f64)> {
    flat.chunks(2)
        .map(|c| (c[0].to_f64(), c[1].to_f64()))
        .collect()
}

/// Whether the GPU kernels can run this call: built with them, `f32`, and an
/// even number of bits up to 8 (the kernel handles bits two at a time).
fn check_cuda<T: Real>(num_bits: usize) -> Result<()> {
    if !cfg!(feature = "cuda") {
        return Err(Error::Unsupported(
            "this build of sionna-rs has no CUDA kernels".into(),
        ));
    }
    if T::NAME != "float32" {
        return Err(Error::Unsupported(format!(
            "the GPU demapper runs in float32 only, got {}",
            T::NAME
        )));
    }
    if !(num_bits.is_multiple_of(2) && num_bits <= 8) {
        return Err(Error::Unsupported(format!(
            "the GPU demapper supports 2, 4, 6 or 8 bits per symbol, got {num_bits}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phy::mapping::{demap as reference, demap_grad as reference_grad};

    /// 16 points on a 4 x 4 grid, in label order. Any distinct points do: these
    /// tests compare the operation with the reference, not with Sionna.
    fn points() -> Vec<(f64, f64)> {
        (0..16)
            .map(|c| (f64::from(c % 4) - 1.5, f64::from(c / 4) - 1.5))
            .collect()
    }

    /// `n` received symbols and noise variances, spread over the grid.
    fn symbols(n: usize) -> (Vec<(f64, f64)>, Vec<f64>) {
        let y = (0..n)
            .map(|k| {
                let t = k as f64;
                (2.0 * (0.37 * t).sin(), 2.0 * (0.71 * t).cos())
            })
            .collect();
        let no = (0..n).map(|k| 0.1 + 0.05 * (k % 7) as f64).collect();
        (y, no)
    }

    fn flat<T: Real>(pairs: &[(f64, f64)]) -> Vec<T> {
        pairs
            .iter()
            .flat_map(|&(r, i)| [T::from_f64(r), T::from_f64(i)])
            .collect()
    }

    fn cast<T: Real>(xs: &[f64]) -> Vec<T> {
        xs.iter().map(|&x| T::from_f64(x)).collect()
    }

    /// `ops::demap` on CPU through raw pointers, as the Python binding calls it.
    fn run<T: Real>(y: &[(f64, f64)], no: &[f64], method: Method) -> Result<Vec<T>> {
        let (points, n) = (points(), y.len());
        let (y, no, points) = (flat::<T>(y), cast::<T>(no), flat::<T>(&points));
        let mut llr = vec![T::from_f64(0.0); n * 4];
        let shape = DemapShape { n, num_bits: 4 };
        // SAFETY: every buffer has the sizes in the module header.
        unsafe {
            demap(
                llr.as_mut_ptr(),
                y.as_ptr(),
                no.as_ptr(),
                points.as_ptr(),
                shape,
                method,
                Device::Cpu,
            )
        }?;
        Ok(llr)
    }

    #[test]
    fn shape_takes_1_to_16_bits() {
        for num_bits in [1, 16] {
            assert!(DemapShape { n: 1, num_bits }.check().is_ok());
        }
        for num_bits in [0, 17] {
            let err = DemapShape { n: 1, num_bits }.check().unwrap_err();
            assert!(matches!(err, Error::Invalid(_)), "{err:?}");
        }
    }

    #[test]
    fn cpu_matches_the_reference_across_chunks() {
        // Two full rayon chunks and a partial one.
        let (y, no) = symbols(2 * CPU_CHUNK + 37);
        for method in [Method::App, Method::MaxLog] {
            let llr = run::<f64>(&y, &no, method).unwrap();
            assert_eq!(llr, reference(&y, &no, &points(), method), "{method:?}");
        }
    }

    #[test]
    fn cpu_float32_is_the_reference_rounded() {
        // Inputs rounded to f32 first, then computed in f64 and rounded once.
        let (y, no) = symbols(300);
        let round = |x: f64| f64::from(x as f32);
        let y32: Vec<_> = y.iter().map(|&(r, i)| (round(r), round(i))).collect();
        let no32: Vec<_> = no.iter().map(|&x| round(x)).collect();
        let llr = run::<f32>(&y, &no, Method::App).unwrap();
        let expected = cast::<f32>(&reference(&y32, &no32, &points(), Method::App));
        assert_eq!(llr, expected);
    }

    #[test]
    fn cpu_gradients_match_the_reference_across_chunks() {
        let (y, no) = symbols(CPU_CHUNK + 5);
        let n = y.len();
        let grad_llr: Vec<f64> = (0..n * 4).map(|i| ((i % 5) as f64) - 2.0).collect();
        for method in [Method::App, Method::MaxLog] {
            let (yf, pf) = (flat::<f64>(&y), flat::<f64>(&points()));
            let (mut grad_y, mut grad_no) = (vec![0.0; 2 * n], vec![0.0; n]);
            // SAFETY: every buffer has the sizes in the module header.
            unsafe {
                demap_grad(
                    grad_y.as_mut_ptr(),
                    grad_no.as_mut_ptr(),
                    grad_llr.as_ptr(),
                    yf.as_ptr(),
                    no.as_ptr(),
                    pf.as_ptr(),
                    DemapShape { n, num_bits: 4 },
                    method,
                    Device::Cpu,
                )
            }
            .unwrap();
            let (ref_y, ref_no) = reference_grad(&grad_llr, &y, &no, &points(), method);
            assert_eq!(grad_y, flat::<f64>(&ref_y), "{method:?}");
            assert_eq!(grad_no, ref_no, "{method:?}");
        }
    }

    #[test]
    fn no_symbols_is_no_work() {
        assert!(run::<f32>(&[], &[], Method::App).unwrap().is_empty());
    }

    #[test]
    fn gpu_refuses_what_the_kernels_cannot_run() {
        let unsupported = |r: Result<()>| matches!(r, Err(Error::Unsupported(_)));
        assert!(unsupported(check_cuda::<f64>(4)));
        assert!(unsupported(check_cuda::<f32>(3)));
        assert!(unsupported(check_cuda::<f32>(10)));
        // Without the kernels, every GPU call is refused, never run.
        assert_eq!(check_cuda::<f32>(4).is_ok(), cfg!(feature = "cuda"));
    }
}

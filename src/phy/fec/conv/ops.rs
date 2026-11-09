//! The convolutional-code operations: encoding, Viterbi and BCJR decoding of
//! a batch of codewords.
//!
//! On CPU each runs its reference version (`trellis.rs`, `viterbi.rs`,
//! `bcjr.rs`) on each codeword, across the batch with rayon, in `f64` whatever
//! the element type. On GPU (`cuda` feature, `f32`) each queues its single-
//! launch `cutile-rs` kernel (`cuda/`) on PyTorch's stream.
//!
//! All buffers are owned by the caller (PyTorch) and passed as raw pointers on
//! the tensors' device, laid out as:
//! - `to_nodes`, `op_by_fromnode`: `[ns, 2]` `i32`, the trellis (`trellis.rs`);
//! - encoding: `bits`: `[batch, k]` 0.0 or 1.0; `cw`: `[batch, (k + num_term) conv_n]`;
//! - decoding: `y`: `[batch, num_syms conv_n]` channel logits (or bits, for
//!   hard Viterbi decoding);
//! - Viterbi: `u_hat`: `[batch, num_syms]` the inputs of the decoded path, as
//!   0.0 and 1.0;
//! - BCJR: `llr_a`: `[batch, num_syms]` a priori logits; `llr`: `[batch,
//!   num_syms]` a posteriori logits of the inputs.

use rayon::prelude::*;

pub use super::bcjr::Algorithm;
use super::trellis::{self, Trellis};
use super::{bcjr, viterbi};
use crate::{Device, Error, Real, Result};

/// The code and the sizes of one call.
#[derive(Clone, Copy, Debug)]
pub struct ConvShape {
    pub batch: usize,
    pub ns: usize,       // trellis states
    pub conv_n: usize,   // output bits per input bit
    pub num_syms: usize, // trellis steps per codeword
}

fn check_cuda<T: Real>() -> Result<()> {
    if !cfg!(feature = "cuda") {
        return Err(Error::Unsupported(
            "this build of sionna-rs has no CUDA kernels".into(),
        ));
    }
    if T::NAME != "float32" {
        return Err(Error::Unsupported(format!(
            "the GPU convolutional engine runs in float32 only, got {}",
            T::NAME
        )));
    }
    Ok(())
}

/// The trellis of the caller's tables.
///
/// # Safety
/// `to_nodes` and `op_by_fromnode` must hold `2 ns` CPU values each.
unsafe fn trellis(
    to_nodes: *const i32,
    op_by_fromnode: *const i32,
    shape: ConvShape,
) -> Result<Trellis> {
    // SAFETY: forwarded from the caller.
    let (to, op) = unsafe {
        (
            std::slice::from_raw_parts(to_nodes, 2 * shape.ns),
            std::slice::from_raw_parts(op_by_fromnode, 2 * shape.ns),
        )
    };
    Trellis::new(to, op, shape.conv_n)
}

fn widen<T: Real>(x: &[T]) -> Vec<f64> {
    x.iter().map(|v| v.to_f64()).collect()
}

/// Encodes `shape.batch` blocks of `k = num_syms - num_term` bits.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes in the module
/// header, and `cw` must not overlap the inputs.
pub unsafe fn encode<T: Real>(
    cw: *mut T,
    bits: *const T,
    to_nodes: *const i32,
    op_by_fromnode: *const i32,
    shape: ConvShape,
    num_term: usize,
    device: Device,
) -> Result<()> {
    let ConvShape {
        batch,
        ns,
        conv_n,
        num_syms,
    } = shape;
    let k = num_syms.checked_sub(num_term).ok_or_else(|| {
        Error::Invalid(format!(
            "{num_term} terminating steps exceed {num_syms} steps"
        ))
    })?;
    match device {
        Device::Cpu => {
            // SAFETY: the caller guarantees these sizes on the CPU.
            let tr = unsafe { trellis(to_nodes, op_by_fromnode, shape)? };
            if batch == 0 || num_syms == 0 {
                return Ok(()); // PyTorch's empty tensors may have null pointers
            }
            // SAFETY: as above.
            let (cw, bits) = unsafe {
                (
                    std::slice::from_raw_parts_mut(cw, batch * num_syms * conv_n),
                    std::slice::from_raw_parts(bits, batch * k),
                )
            };
            let width = num_syms * conv_n;
            cw.par_chunks_mut(width)
                .enumerate()
                .try_for_each(|(row, out)| {
                    let u = bits[row * k..(row + 1) * k]
                        .iter()
                        .map(|b| match b.to_f64() {
                            0.0 => Ok(0),
                            1.0 => Ok(1),
                            v => Err(Error::Invalid(format!("the bits must be 0 or 1, got {v}"))),
                        })
                        .collect::<Result<Vec<u8>>>()?;
                    let mut c = vec![0; width];
                    trellis::encode(&tr, &u, num_term, &mut c);
                    for (dst, &b) in out.iter_mut().zip(&c) {
                        *dst = T::from_f64(f64::from(b));
                    }
                    Ok(())
                })
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>()?;
            if batch == 0 || num_syms == 0 {
                return Ok(());
            }
            #[cfg(feature = "cuda")]
            {
                let launch = super::cuda::Launch {
                    rows: batch,
                    ns,
                    conv_n,
                    num_syms,
                };
                // SAFETY: forwarded from the caller.
                unsafe {
                    super::cuda::encode(
                        cw as u64,
                        bits as u64,
                        to_nodes as u64,
                        op_by_fromnode as u64,
                        launch,
                        k,
                        index,
                        stream,
                    )
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (index, stream, ns);
                unreachable!()
            }
        }
    }
}

/// Viterbi-decodes `shape.batch` codewords; `hard` takes bits, not logits.
///
/// On CPU, `from_nodes`, `op_by_tonode`, `ip_by_tonode`, `work_f` and `survivor`
/// are ignored (may be null). On GPU, `to_nodes` and `op_by_fromnode` are
/// ignored, and the other five pointers must be valid device buffers.
///
/// # Safety
/// As for [`encode`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode_viterbi<T: Real>(
    u_hat: *mut T,
    y: *const T,
    to_nodes: *const i32,
    op_by_fromnode: *const i32,
    from_nodes: *const i32,
    op_by_tonode: *const i32,
    ip_by_tonode: *const i32,
    work_f: *mut T,
    survivor: *mut u8,
    shape: ConvShape,
    hard: bool,
    terminate: bool,
    device: Device,
) -> Result<()> {
    let ConvShape {
        batch,
        ns,
        conv_n,
        num_syms,
    } = shape;
    match device {
        Device::Cpu => {
            // SAFETY: the caller guarantees these sizes on the CPU.
            let tr = unsafe { trellis(to_nodes, op_by_fromnode, shape)? };
            if batch == 0 || num_syms == 0 {
                return Ok(());
            }
            // SAFETY: as above.
            let (u_hat, y) = unsafe {
                (
                    std::slice::from_raw_parts_mut(u_hat, batch * num_syms),
                    std::slice::from_raw_parts(y, batch * num_syms * conv_n),
                )
            };
            u_hat
                .par_chunks_mut(num_syms)
                .zip(y.par_chunks(num_syms * conv_n))
                .for_each(|(out, y)| {
                    let mut u = vec![0; num_syms];
                    viterbi::decode(&tr, &widen(y), hard, terminate, &mut u);
                    for (dst, &b) in out.iter_mut().zip(&u) {
                        *dst = T::from_f64(f64::from(b));
                    }
                });
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>()?;
            if batch == 0 || num_syms == 0 {
                return Ok(());
            }
            #[cfg(feature = "cuda")]
            {
                let launch = super::cuda::Launch {
                    rows: batch,
                    ns,
                    conv_n,
                    num_syms,
                };
                // SAFETY: forwarded from the caller.
                unsafe {
                    super::cuda::decode_viterbi(
                        u_hat as u64,
                        y as u64,
                        from_nodes as u64,
                        op_by_tonode as u64,
                        ip_by_tonode as u64,
                        work_f as u64,
                        survivor as u64,
                        launch,
                        hard,
                        terminate,
                        index,
                        stream,
                    )
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (
                    index,
                    stream,
                    ns,
                    from_nodes,
                    op_by_tonode,
                    ip_by_tonode,
                    work_f,
                    survivor,
                );
                unreachable!()
            }
        }
    }
}

/// BCJR-decodes `shape.batch` codewords.
///
/// On CPU, `from_nodes`, `op_by_tonode`, `ip_by_tonode`, `alpha` and `work_f`
/// are ignored (may be null). On GPU, all pointers must be valid device buffers.
///
/// # Safety
/// As for [`encode`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode_bcjr<T: Real>(
    llr: *mut T,
    y: *const T,
    llr_a: *const T,
    to_nodes: *const i32,
    op_by_fromnode: *const i32,
    from_nodes: *const i32,
    op_by_tonode: *const i32,
    ip_by_tonode: *const i32,
    alpha: *mut T,
    work_f: *mut T,
    shape: ConvShape,
    algorithm: Algorithm,
    terminate: bool,
    device: Device,
) -> Result<()> {
    let ConvShape {
        batch,
        ns,
        conv_n,
        num_syms,
    } = shape;
    match device {
        Device::Cpu => {
            // SAFETY: the caller guarantees these sizes on the CPU.
            let tr = unsafe { trellis(to_nodes, op_by_fromnode, shape)? };
            if batch == 0 || num_syms == 0 {
                return Ok(());
            }
            // SAFETY: as above.
            let (llr, y, llr_a) = unsafe {
                (
                    std::slice::from_raw_parts_mut(llr, batch * num_syms),
                    std::slice::from_raw_parts(y, batch * num_syms * conv_n),
                    std::slice::from_raw_parts(llr_a, batch * num_syms),
                )
            };
            llr.par_chunks_mut(num_syms)
                .zip(y.par_chunks(num_syms * conv_n))
                .zip(llr_a.par_chunks(num_syms))
                .for_each(|((out, y), la)| {
                    let mut l = vec![0.0; num_syms];
                    bcjr::decode(&tr, &widen(y), &widen(la), algorithm, terminate, &mut l);
                    for (dst, &v) in out.iter_mut().zip(&l) {
                        *dst = T::from_f64(v);
                    }
                });
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>()?;
            if batch == 0 || num_syms == 0 {
                return Ok(());
            }
            #[cfg(feature = "cuda")]
            {
                let launch = super::cuda::Launch {
                    rows: batch,
                    ns,
                    conv_n,
                    num_syms,
                };
                // SAFETY: forwarded from the caller.
                unsafe {
                    super::cuda::decode_bcjr(
                        llr as u64,
                        y as u64,
                        llr_a as u64,
                        to_nodes as u64,
                        from_nodes as u64,
                        op_by_fromnode as u64,
                        op_by_tonode as u64,
                        ip_by_tonode as u64,
                        alpha as u64,
                        work_f as u64,
                        launch,
                        algorithm,
                        terminate,
                        index,
                        stream,
                    )
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (
                    index,
                    stream,
                    ns,
                    from_nodes,
                    op_by_tonode,
                    ip_by_tonode,
                    alpha,
                    work_f,
                );
                unreachable!()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::trellis::tests::{bits, tables};
    use super::*;

    fn shape(batch: usize, num_syms: usize) -> ConvShape {
        ConvShape {
            batch,
            ns: 4,
            conv_n: 2,
            num_syms,
        }
    }

    #[test]
    fn a_batch_round_trips_and_each_row_decodes_alone() {
        let (to, op) = tables(&["101", "111"], false);
        let u: Vec<f64> = [bits(12, 1), bits(12, 2)]
            .concat()
            .iter()
            .map(|&b| f64::from(b))
            .collect();
        let mut cw = vec![0.0; 2 * 14 * 2];
        let mut u_hat = vec![0.0; 2 * 14];
        let mut llr = vec![0.0; 2 * 14];
        // SAFETY: every buffer has the sizes in the module header.
        unsafe {
            encode(
                cw.as_mut_ptr(),
                u.as_ptr(),
                to.as_ptr(),
                op.as_ptr(),
                shape(2, 14),
                2,
                Device::Cpu,
            )
            .unwrap();
            let y: Vec<f64> = cw.iter().map(|&b| 4.0 * (2.0 * b - 1.0)).collect();
            decode_viterbi(
                u_hat.as_mut_ptr(),
                y.as_ptr(),
                to.as_ptr(),
                op.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                shape(2, 14),
                false,
                true,
                Device::Cpu,
            )
            .unwrap();
            let la = vec![0.0; 28];
            decode_bcjr(
                llr.as_mut_ptr(),
                y.as_ptr(),
                la.as_ptr(),
                to.as_ptr(),
                op.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                shape(2, 14),
                Algorithm::Log,
                true,
                Device::Cpu,
            )
            .unwrap();
            let mut alone = vec![0.0; 14];
            decode_bcjr(
                alone.as_mut_ptr(),
                y[28..].as_ptr(),
                la.as_ptr(),
                to.as_ptr(),
                op.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                shape(1, 14),
                Algorithm::Log,
                true,
                Device::Cpu,
            )
            .unwrap();
            assert_eq!(llr[14..], alone[..]);
        }
        for row in 0..2 {
            assert_eq!(u_hat[row * 14..row * 14 + 12], u[row * 12..(row + 1) * 12]);
            assert_eq!(u_hat[row * 14 + 12..(row + 1) * 14], [0.0, 0.0]);
        }
        let decided: Vec<f64> = llr.iter().map(|&l| f64::from(u8::from(l > 0.0))).collect();
        assert_eq!(decided, u_hat);
    }

    #[test]
    fn float32_is_float64_rounded_once() {
        let (to, op) = tables(&["1011", "1101"], true);
        let shape = ConvShape {
            batch: 1,
            ns: 8,
            conv_n: 2,
            num_syms: 10,
        };
        let y32: Vec<f32> = (0..20)
            .map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.37)
            .collect();
        let y64: Vec<f64> = y32.iter().map(|&v| f64::from(v)).collect();
        let (la32, la64) = (vec![0.0f32; 10], vec![0.0f64; 10]);
        let (mut l32, mut l64) = (vec![0.0f32; 10], vec![0.0f64; 10]);
        // SAFETY: every buffer has the sizes in the module header.
        unsafe {
            decode_bcjr(
                l32.as_mut_ptr(),
                y32.as_ptr(),
                la32.as_ptr(),
                to.as_ptr(),
                op.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                shape,
                Algorithm::Map,
                false,
                Device::Cpu,
            )
            .unwrap();
            decode_bcjr(
                l64.as_mut_ptr(),
                y64.as_ptr(),
                la64.as_ptr(),
                to.as_ptr(),
                op.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                shape,
                Algorithm::Map,
                false,
                Device::Cpu,
            )
            .unwrap();
        }
        assert_eq!(l32, l64.iter().map(|&v| v as f32).collect::<Vec<_>>());
    }

    #[test]
    fn bad_inputs_and_gpus_are_refused() {
        let (to, op) = tables(&["101", "111"], false);
        let (mut cw, bad) = (vec![0.0f64; 8], vec![0.0, 2.0, 1.0, 0.0]);
        // SAFETY: the buffers have the sizes in the module header.
        let r = unsafe {
            encode(
                cw.as_mut_ptr(),
                bad.as_ptr(),
                to.as_ptr(),
                op.as_ptr(),
                shape(1, 4),
                0,
                Device::Cpu,
            )
        };
        assert!(matches!(r, Err(Error::Invalid(_))));
        // SAFETY: refused before any pointer is read.
        let r = unsafe {
            encode(
                cw.as_mut_ptr(),
                bad.as_ptr(),
                to.as_ptr(),
                op.as_ptr(),
                shape(1, 4),
                5,
                Device::Cpu,
            )
        };
        assert!(matches!(r, Err(Error::Invalid(_))));
        let gpu = Device::Cuda {
            index: 0,
            stream: 0,
        };
        // SAFETY: refused before any pointer is read (f64 on GPU is unsupported).
        let r = unsafe {
            decode_viterbi(
                cw.as_mut_ptr(),
                bad.as_ptr(),
                to.as_ptr(),
                op.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                shape(1, 2),
                false,
                false,
                gpu,
            )
        };
        assert!(matches!(r, Err(Error::Unsupported(_))));
    }

    #[test]
    fn an_empty_batch_is_no_work() {
        let (to, op) = tables(&["101", "111"], false);
        let mut out: Vec<f64> = vec![];
        // SAFETY: empty buffers for an empty batch; the tables are [4, 2].
        unsafe {
            decode_viterbi(
                out.as_mut_ptr(),
                [].as_ptr(),
                to.as_ptr(),
                op.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                shape(0, 5),
                true,
                false,
                Device::Cpu,
            )
        }
        .unwrap();
    }
}

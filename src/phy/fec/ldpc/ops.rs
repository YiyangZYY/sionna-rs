//! The LDPC decoding operation: flooding belief propagation for a batch of
//! codewords.
//!
//! On CPU it runs the reference version (`decode.rs`) on each codeword, across
//! the batch with rayon, in `f64` whatever the element type. There is no GPU
//! kernel yet: the Python side decodes on a GPU in PyTorch.
//!
//! All buffers are owned by the caller (PyTorch) and passed as raw pointers,
//! laid out as:
//! - `cn_of_edge`, `vn_of_edge`: `[num_edges]` `i64`, the check and variable
//!   node of each edge; the edges' order is the state's order;
//! - `llr`: `[batch, num_vns]` channel logits;
//! - `state_in`: `[batch, num_edges]` v2c messages (logits) to resume from, or
//!   null to start from the channel;
//! - `x_hat`: `[batch, num_vns]` output logits;
//! - `state_out`: `[batch, num_edges]` the v2c messages at the end.

use rayon::prelude::*;

use super::{Graph, Options, decode as decode_one};
use crate::{Device, Error, Real, Result};

/// The sizes of one decoding call.
#[derive(Clone, Copy, Debug)]
pub struct DecodeShape {
    pub batch: usize,
    pub num_cns: usize,
    pub num_vns: usize,
    pub num_edges: usize,
}

/// Decodes `shape.batch` codewords.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes in the module header
/// (`state_in` may be null), and the outputs must not overlap the inputs.
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode<T: Real>(
    x_hat: *mut T,
    state_out: *mut T,
    llr: *const T,
    state_in: *const T,
    cn_of_edge: *const i64,
    vn_of_edge: *const i64,
    shape: DecodeShape,
    options: Options,
    device: Device,
) -> Result<()> {
    let DecodeShape {
        batch,
        num_cns,
        num_vns,
        num_edges,
    } = shape;
    if let Device::Cuda { .. } = device {
        return Err(Error::Unsupported(
            "the LDPC decoder has no GPU kernel yet".into(),
        ));
    }
    // SAFETY: the caller guarantees these sizes on the CPU.
    let (x_hat, state_out, llr, state_in, cn, vn) = unsafe {
        (
            std::slice::from_raw_parts_mut(x_hat, batch * num_vns),
            std::slice::from_raw_parts_mut(state_out, batch * num_edges),
            std::slice::from_raw_parts(llr, batch * num_vns),
            (!state_in.is_null()).then(|| std::slice::from_raw_parts(state_in, batch * num_edges)),
            std::slice::from_raw_parts(cn_of_edge, num_edges),
            std::slice::from_raw_parts(vn_of_edge, num_edges),
        )
    };
    let index = |i: &i64| {
        usize::try_from(*i).map_err(|_| Error::Invalid(format!("negative node index {i}")))
    };
    let cn: Vec<usize> = cn.iter().map(index).collect::<Result<_>>()?;
    let vn: Vec<usize> = vn.iter().map(index).collect::<Result<_>>()?;
    let graph = Graph::new(&cn, &vn, num_cns, num_vns)?;
    if batch == 0 {
        return Ok(());
    }
    if num_edges == 0 {
        return Err(Error::Invalid("the parity-check matrix has no ones".into()));
    }

    x_hat
        .par_chunks_mut(num_vns)
        .zip(state_out.par_chunks_mut(num_edges))
        .enumerate()
        .for_each(|(b, (x_hat, state_out))| {
            let widen = |xs: &[T]| xs.iter().map(|x| x.to_f64()).collect::<Vec<_>>();
            let llr = widen(&llr[b * num_vns..(b + 1) * num_vns]);
            let state = state_in.map(|s| widen(&s[b * num_edges..(b + 1) * num_edges]));
            let (mut x, mut s) = (vec![0.0; num_vns], vec![0.0; num_edges]);
            decode_one(&graph, options, &llr, state.as_deref(), &mut x, &mut s);
            for (dst, &v) in x_hat.iter_mut().zip(&x) {
                *dst = T::from_f64(v);
            }
            for (dst, &v) in state_out.iter_mut().zip(&s) {
                *dst = T::from_f64(v);
            }
        });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phy::fec::ldpc::CheckNodeRule;

    /// The (7, 4) Hamming code's edges, ordered by variable node.
    fn hamming() -> (Vec<i64>, Vec<i64>) {
        let rows: [&[i64]; 3] = [&[0, 1, 2, 4], &[0, 1, 3, 5], &[0, 2, 3, 6]];
        let mut edges: Vec<(i64, i64)> = rows
            .iter()
            .enumerate()
            .flat_map(|(c, r)| r.iter().map(move |&v| (c as i64, v)))
            .collect();
        edges.sort_by_key(|&(c, v)| (v, c));
        edges.into_iter().unzip()
    }

    fn run<T: Real>(llr: &[T], batch: usize, state: Option<&[T]>) -> Result<(Vec<T>, Vec<T>)> {
        let (cn, vn) = hamming();
        let shape = DecodeShape {
            batch,
            num_cns: 3,
            num_vns: 7,
            num_edges: cn.len(),
        };
        let options = Options {
            rule: CheckNodeRule::BoxplusPhi,
            num_iter: 3,
            llr_max: Some(20.0),
        };
        let mut x = vec![T::from_f64(0.0); batch * 7];
        let mut s = vec![T::from_f64(0.0); batch * cn.len()];
        let state = state.map_or(std::ptr::null(), |s| s.as_ptr());
        // SAFETY: every buffer has the sizes in the module header.
        unsafe {
            decode(
                x.as_mut_ptr(),
                s.as_mut_ptr(),
                llr.as_ptr(),
                state,
                cn.as_ptr(),
                vn.as_ptr(),
                shape,
                options,
                Device::Cpu,
            )
        }?;
        Ok((x, s))
    }

    #[test]
    fn each_codeword_is_decoded_on_its_own() {
        // A batch gives what each codeword gives alone, also resumed.
        let a = [0.5, -1.0, 2.0, -0.1, 1.5, 0.3, -3.0];
        let b = [-2.0, 0.4, 0.1, 1.0, -0.5, 2.5, 0.7];
        let both: Vec<f64> = a.iter().chain(&b).copied().collect();
        let (x, s) = run(&both, 2, None).unwrap();
        let (xa, sa) = run(&a, 1, None).unwrap();
        let (xb, sb) = run(&b, 1, None).unwrap();
        assert_eq!(x, [xa, xb].concat());
        let (x2, _) = run(&both, 2, Some(&s)).unwrap();
        let (xb2, _) = run(&b, 1, Some(&sb)).unwrap();
        assert_eq!(x2[7..], xb2[..]);
        assert_eq!(s[..12], sa[..]);
    }

    #[test]
    fn float32_is_float64_rounded_once() {
        let llr = [0.5f32, -1.0, 2.0, -0.1, 1.5, 0.3, -3.0];
        let wide: Vec<f64> = llr.iter().map(|&v| f64::from(v)).collect();
        let (x32, _) = run(&llr, 1, None).unwrap();
        let (x64, _) = run(&wide, 1, None).unwrap();
        assert_eq!(x32, x64.iter().map(|&v| v as f32).collect::<Vec<_>>());
    }

    #[test]
    fn an_empty_batch_is_no_work() {
        assert!(run::<f64>(&[], 0, None).unwrap().0.is_empty());
    }

    #[test]
    fn a_gpu_is_refused() {
        let (cn, vn) = hamming();
        let shape = DecodeShape {
            batch: 0,
            num_cns: 3,
            num_vns: 7,
            num_edges: cn.len(),
        };
        let options = Options {
            rule: CheckNodeRule::MinSum,
            num_iter: 1,
            llr_max: None,
        };
        let device = Device::Cuda {
            index: 0,
            stream: 0,
        };
        // SAFETY: never dereferenced: the GPU is refused first.
        let r = unsafe {
            decode::<f32>(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                cn.as_ptr(),
                vn.as_ptr(),
                shape,
                options,
                device,
            )
        };
        assert!(matches!(r, Err(Error::Unsupported(_))));
    }
}

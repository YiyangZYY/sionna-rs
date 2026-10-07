//! The LDPC decoding operation: flooding belief propagation for a batch of
//! codewords.
//!
//! On CPU it runs the reference version (`decode.rs`) on each codeword, across
//! the batch with rayon, in `f64` whatever the element type. On a GPU it runs
//! the kernels in `cuda/`, in `f32`.
//!
//! All buffers are owned by the caller (PyTorch) and passed as raw pointers on
//! the tensors' device, laid out as:
//! - `cn_edges`: `[num_cns, cn_width]` `i32`, each check node's edges, padded
//!   with -1; `vn_edges`: `[num_vns, vn_width]` likewise. Every edge appears
//!   once in each; the edges' numbers are the state's order;
//! - `llr`: `[batch, vn_stride]` channel logits, of which the first `num_vns`
//!   of each row are the code's;
//! - `state_in`: `[batch, edge_stride]` v2c messages (logits) to resume from,
//!   or null to start from the channel;
//! - `x_hat`: `[batch, vn_stride]` output logits;
//! - `state_out`: `[batch, edge_stride]` the v2c messages at the end;
//! - `work` (GPU only, null on CPU): `[(2 * num_edges + num_vns) * batch]`,
//!   overwritten.
//!
//! On a GPU the caller pads: `batch` to a multiple of `cuda::BLOCK` rows, the
//! strides to multiples of 16, and the table widths to powers of two (up to
//! 64). It also builds the tables, which the GPU path does not check.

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
    pub cn_width: usize,
    pub vn_width: usize,
    pub vn_stride: usize,   // row length of `llr` and `x_hat`
    pub edge_stride: usize, // row length of `state_in` and `state_out`
}

impl DecodeShape {
    fn check(self) -> Result<Self> {
        if self.vn_stride < self.num_vns || self.edge_stride < self.num_edges {
            return Err(Error::Invalid("rows shorter than the code".into()));
        }
        if self.num_edges == 0 {
            return Err(Error::Invalid("the parity-check matrix has no ones".into()));
        }
        Ok(self)
    }
}

/// Decodes `shape.batch` codewords. On a GPU it returns as soon as the kernels
/// are queued on the stream.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes in the module header
/// (`state_in` may be null, and `work` on CPU), and the outputs must not
/// overlap the inputs.
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode<T: Real>(
    x_hat: *mut T,
    state_out: *mut T,
    llr: *const T,
    state_in: *const T,
    cn_edges: *const i32,
    vn_edges: *const i32,
    work: *mut T,
    shape: DecodeShape,
    options: Options,
    device: Device,
) -> Result<()> {
    let shape = shape.check()?;
    match device {
        Device::Cpu => {
            // SAFETY: forwarded from the caller.
            unsafe {
                decode_cpu(
                    x_hat, state_out, llr, state_in, cn_edges, vn_edges, shape, options,
                )
            }
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>(shape)?;
            if work.is_null() {
                return Err(Error::Invalid("the GPU decoder needs a work buffer".into()));
            }
            if shape.batch == 0 {
                return Ok(());
            }
            #[cfg(feature = "cuda")]
            {
                use super::cuda::{Launch, decode as launch};
                let DecodeShape {
                    batch,
                    num_cns,
                    num_vns,
                    num_edges,
                    cn_width,
                    vn_width,
                    vn_stride,
                    edge_stride,
                } = shape;
                let sizes = Launch {
                    rows: batch,
                    num_cns,
                    num_vns,
                    num_edges,
                    cn_width,
                    vn_width,
                    vn_stride,
                    edge_stride,
                };
                let llr_max = options.llr_max.map_or(f32::INFINITY, |m| m as f32);
                // SAFETY: forwarded from the caller; `T` is `f32` (`check_cuda`).
                unsafe {
                    launch(
                        x_hat as u64,
                        state_out as u64,
                        llr as u64,
                        state_in as u64,
                        cn_edges as u64,
                        vn_edges as u64,
                        work as u64,
                        sizes,
                        options.rule,
                        options.num_iter,
                        llr_max,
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

/// The CPU path: the reference version on each codeword, across the batch.
///
/// # Safety
/// As for [`decode`], with every pointer on the CPU.
#[allow(clippy::too_many_arguments)]
unsafe fn decode_cpu<T: Real>(
    x_hat: *mut T,
    state_out: *mut T,
    llr: *const T,
    state_in: *const T,
    cn_edges: *const i32,
    vn_edges: *const i32,
    shape: DecodeShape,
    options: Options,
) -> Result<()> {
    let DecodeShape {
        batch,
        num_cns,
        num_vns,
        num_edges,
        cn_width,
        vn_width,
        vn_stride,
        edge_stride,
    } = shape;
    // SAFETY: the caller guarantees these sizes on the CPU.
    let (x_hat, state_out, llr, state_in, cn_edges, vn_edges) = unsafe {
        (
            std::slice::from_raw_parts_mut(x_hat, batch * vn_stride),
            std::slice::from_raw_parts_mut(state_out, batch * edge_stride),
            std::slice::from_raw_parts(llr, batch * vn_stride),
            (!state_in.is_null())
                .then(|| std::slice::from_raw_parts(state_in, batch * edge_stride)),
            std::slice::from_raw_parts(cn_edges, num_cns * cn_width),
            std::slice::from_raw_parts(vn_edges, num_vns * vn_width),
        )
    };
    let graph = graph(cn_edges, cn_width, vn_edges, vn_width, num_edges)?;
    if batch == 0 {
        return Ok(());
    }

    x_hat
        .par_chunks_mut(vn_stride)
        .zip(state_out.par_chunks_mut(edge_stride))
        .enumerate()
        .for_each(|(b, (x_hat, state_out))| {
            let widen = |xs: &[T]| xs.iter().map(|x| x.to_f64()).collect::<Vec<_>>();
            let llr = widen(&llr[b * vn_stride..][..num_vns]);
            let state = state_in.map(|s| widen(&s[b * edge_stride..][..num_edges]));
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

/// The graph from its edge tables, checking that every edge appears exactly
/// once in each.
fn graph(
    cn_edges: &[i32],
    cn_width: usize,
    vn_edges: &[i32],
    vn_width: usize,
    num_edges: usize,
) -> Result<Graph> {
    let node_of_edge = |table: &[i32], width: usize, kind: &str| -> Result<Vec<usize>> {
        let mut node = vec![usize::MAX; num_edges];
        for (n, row) in table.chunks(width.max(1)).enumerate() {
            for &e in row.iter().filter(|&&e| e >= 0) {
                match node.get_mut(e as usize) {
                    Some(slot) if *slot == usize::MAX => *slot = n,
                    Some(_) => {
                        return Err(Error::Invalid(format!(
                            "edge {e} appears twice in the {kind}-node table"
                        )));
                    }
                    None => {
                        return Err(Error::Invalid(format!(
                            "edge {e} is past the last edge, {num_edges}"
                        )));
                    }
                }
            }
        }
        if let Some(e) = node.iter().position(|&n| n == usize::MAX) {
            return Err(Error::Invalid(format!(
                "edge {e} is missing from the {kind}-node table"
            )));
        }
        Ok(node)
    };
    let cn = node_of_edge(cn_edges, cn_width, "check")?;
    let vn = node_of_edge(vn_edges, vn_width, "variable")?;
    let (num_cns, num_vns) = (
        cn_edges.len() / cn_width.max(1),
        vn_edges.len() / vn_width.max(1),
    );
    Graph::new(&cn, &vn, num_cns, num_vns)
}

/// Whether the GPU kernels can run this call: built with them, `f32`, and
/// tables a power of two up to 64 wide.
fn check_cuda<T: Real>(shape: DecodeShape) -> Result<()> {
    if !cfg!(feature = "cuda") {
        return Err(Error::Unsupported(
            "this build of sionna-rs has no CUDA kernels".into(),
        ));
    }
    if T::NAME != "float32" {
        return Err(Error::Unsupported(format!(
            "the GPU decoder runs in float32 only, got {}",
            T::NAME
        )));
    }
    for width in [shape.cn_width, shape.vn_width] {
        if !width.is_power_of_two() || width > 64 {
            return Err(Error::Unsupported(format!(
                "the GPU decoder takes node degrees up to 64, in tables a power of two wide; got {width}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phy::fec::ldpc::CheckNodeRule;

    /// The (7, 4) Hamming code's tables, edges numbered by variable node, then
    /// check node, and padded to `width` with -1.
    fn hamming(width: usize) -> (Vec<i32>, Vec<i32>) {
        let rows: [&[usize]; 3] = [&[0, 1, 2, 4], &[0, 1, 3, 5], &[0, 2, 3, 6]];
        let mut edges: Vec<(usize, usize)> = rows
            .iter()
            .enumerate()
            .flat_map(|(c, r)| r.iter().map(move |&v| (c, v)))
            .collect();
        edges.sort_by_key(|&(c, v)| (v, c));
        let mut cn = vec![vec![]; 3];
        let mut vn = vec![vec![]; 7];
        for (e, &(c, v)) in edges.iter().enumerate() {
            cn[c].push(e as i32);
            vn[v].push(e as i32);
        }
        let pad = |rows: Vec<Vec<i32>>| -> Vec<i32> {
            rows.into_iter()
                .flat_map(|mut r| {
                    r.resize(width, -1);
                    r
                })
                .collect()
        };
        (pad(cn), pad(vn))
    }

    fn shape(batch: usize, vn_stride: usize, edge_stride: usize) -> DecodeShape {
        DecodeShape {
            batch,
            num_cns: 3,
            num_vns: 7,
            num_edges: 12,
            cn_width: 4,
            vn_width: 4,
            vn_stride,
            edge_stride,
        }
    }

    fn options() -> Options {
        Options {
            rule: CheckNodeRule::BoxplusPhi,
            num_iter: 3,
            llr_max: Some(20.0),
        }
    }

    /// `ops::decode` on CPU through raw pointers, rows `stride` long.
    fn run<T: Real>(
        llr: &[T],
        batch: usize,
        state: Option<&[T]>,
        (vn_stride, edge_stride): (usize, usize),
    ) -> Result<(Vec<T>, Vec<T>)> {
        let (cn, vn) = hamming(4);
        let mut x = vec![T::from_f64(0.0); batch * vn_stride];
        let mut s = vec![T::from_f64(0.0); batch * edge_stride];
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
                std::ptr::null_mut(),
                shape(batch, vn_stride, edge_stride),
                options(),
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
        let (x, s) = run(&both, 2, None, (7, 12)).unwrap();
        let (xa, sa) = run(&a, 1, None, (7, 12)).unwrap();
        let (xb, sb) = run(&b, 1, None, (7, 12)).unwrap();
        assert_eq!(x, [xa, xb].concat());
        let (x2, _) = run(&both, 2, Some(&s), (7, 12)).unwrap();
        let (xb2, _) = run(&b, 1, Some(&sb), (7, 12)).unwrap();
        assert_eq!(x2[7..], xb2[..]);
        assert_eq!(s[..12], sa[..]);
    }

    #[test]
    fn padded_rows_give_the_same_codewords() {
        // Rows 16 long, as on a GPU: the padding is neither read nor written.
        let a = [0.5, -1.0, 2.0, -0.1, 1.5, 0.3, -3.0];
        let (x, s) = run(&a, 1, None, (7, 12)).unwrap();
        let mut wide = vec![99.0; 16];
        wide[..7].copy_from_slice(&a);
        let (xw, sw) = run(&wide, 1, None, (16, 16)).unwrap();
        assert_eq!(xw[..7], x[..]);
        assert_eq!(sw[..12], s[..]);
        assert!(xw[7..].iter().chain(&sw[12..]).all(|&v| v == 0.0));
    }

    #[test]
    fn float32_is_float64_rounded_once() {
        let llr = [0.5f32, -1.0, 2.0, -0.1, 1.5, 0.3, -3.0];
        let wide: Vec<f64> = llr.iter().map(|&v| f64::from(v)).collect();
        let (x32, _) = run(&llr, 1, None, (7, 12)).unwrap();
        let (x64, _) = run(&wide, 1, None, (7, 12)).unwrap();
        assert_eq!(x32, x64.iter().map(|&v| v as f32).collect::<Vec<_>>());
    }

    #[test]
    fn an_empty_batch_is_no_work() {
        assert!(run::<f64>(&[], 0, None, (7, 12)).unwrap().0.is_empty());
    }

    #[test]
    fn tables_must_hold_every_edge_once() {
        let (cn, vn) = hamming(4);
        assert!(graph(&cn, 4, &vn, 4, 12).is_ok());
        let (cn8, vn8) = hamming(8); // wider padding changes nothing
        assert!(graph(&cn8, 8, &vn8, 8, 12).is_ok());
        let mut twice = cn.clone();
        twice[3] = twice[0];
        assert!(graph(&twice, 4, &vn, 4, 12).is_err()); // edge 0 twice, one missing
        let mut past = vn.clone();
        past[0] = 12;
        assert!(graph(&cn, 4, &past, 4, 12).is_err());
    }

    #[test]
    fn gpu_refuses_what_the_kernels_cannot_run() {
        let unsupported = |r: Result<()>| matches!(r, Err(Error::Unsupported(_)));
        let s = shape(64, 16, 16);
        assert!(unsupported(check_cuda::<f64>(s)));
        assert!(unsupported(check_cuda::<f32>(DecodeShape {
            cn_width: 3,
            ..s
        })));
        assert!(unsupported(check_cuda::<f32>(DecodeShape {
            vn_width: 128,
            ..s
        })));
        // Without the kernels, every GPU call is refused, never run.
        assert_eq!(check_cuda::<f32>(s).is_ok(), cfg!(feature = "cuda"));
    }
}

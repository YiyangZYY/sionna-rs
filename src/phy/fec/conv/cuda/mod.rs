//! Launching the convolutional-code kernels on PyTorch's memory and stream.
//!
//! Layouts are those in `../ops.rs` (with `rows` padded to a multiple of
//! [`BLOCK`] on GPU, and all buffers contiguous and 16-byte aligned).

mod bcjr;
mod trellis;
mod viterbi;

use crate::{Error, Result};
use cutile::cuda_async::device_buffer::DevicePointer;
use cutile::prelude::*;

use super::bcjr::Algorithm;
use crate::cuda::BLOCK;
use crate::cuda::borrow::context_and_stream;
use crate::cuda::kernel_cache::{Variant, dynamic_count};
use bcjr::bcjr_kernel;
use trellis::encode_kernel;
use viterbi::viterbi_kernel;

/// Sizes of one convolutional GPU launch.
#[derive(Clone, Copy, Debug)]
pub struct Launch {
    pub rows: usize, // batch padded to a multiple of BLOCK
    pub ns: usize,
    pub conv_n: usize,
    pub num_syms: usize,
}

impl Launch {
    /// Floats in the Viterbi `work_f` buffer: ping-pong metrics + branch metrics.
    pub fn viterbi_work_f_len(&self) -> usize {
        (2 * self.ns + (1usize << self.conv_n)) * self.rows
    }

    /// Bytes in the Viterbi `survivor` buffer.
    pub fn viterbi_survivor_len(&self) -> usize {
        self.num_syms * self.ns * self.rows
    }

    /// Floats in the BCJR `alpha` buffer.
    pub fn bcjr_alpha_len(&self) -> usize {
        (self.num_syms + 1) * self.ns * self.rows
    }

    /// Floats in the BCJR `work_f` buffer: ping-pong betas + per-step symbol metrics.
    pub fn bcjr_work_f_len(&self) -> usize {
        (2 * self.ns + (1usize << self.conv_n)) * self.rows
    }

    fn check(&self, largest: usize) -> Result<()> {
        if self.rows == 0 || !self.rows.is_multiple_of(BLOCK) {
            return Err(Error::Invalid(format!(
                "codewords must be a positive multiple of {BLOCK}, got {}",
                self.rows
            )));
        }
        if self.ns < 2 || !self.ns.is_power_of_two() {
            return Err(Error::Invalid(format!(
                "the trellis must have a power-of-two number of states of at least 2, got {}",
                self.ns
            )));
        }
        if !(1..=8).contains(&self.conv_n) {
            return Err(Error::Invalid(format!(
                "conv_n must be between 1 and 8, got {}",
                self.conv_n
            )));
        }
        if largest > i32::MAX as usize {
            return Err(Error::Unsupported(format!(
                "{} codewords of length {} overflow 32-bit offsets: process fewer at a time",
                self.rows, self.num_syms
            )));
        }
        Ok(())
    }
}

fn ptr<T>(p: u64) -> DevicePointer<T> {
    // SAFETY: address only; the caller guarantees what it points to.
    unsafe { DevicePointer::from_cu_deviceptr(p) }
}

fn gens(parts: &[usize]) -> Vec<String> {
    parts.iter().map(usize::to_string).collect()
}

fn failed<E: std::fmt::Debug>(what: &str) -> impl Fn(E) -> Error + '_ {
    move |e| Error::Cuda(format!("conv {what} launch failed: {e:?}"))
}

/// Queues convolutional encoding on `stream` in a single kernel launch.
///
/// # Safety
/// All pointers must be live device buffers on GPU `device`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn encode(
    cw: u64,
    bits: u64,
    to_nodes: u64,
    op_by_fromnode: u64,
    launch: Launch,
    k: usize,
    device: usize,
    stream: u64,
) -> Result<()> {
    launch.check(launch.rows * launch.num_syms * launch.conv_n)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let row_blocks = (launch.rows / BLOCK) as u32;

    // SAFETY: memory and lifetime are guaranteed by the caller.
    let _ = unsafe {
        encode_kernel::encode(
            ptr::<f32>(cw),
            ptr::<f32>(bits),
            ptr::<i32>(to_nodes),
            ptr::<i32>(op_by_fromnode),
            launch.rows as i32,
            dynamic_count(k)?,
            dynamic_count(launch.num_syms)?,
            dynamic_count(launch.ns)?,
            dynamic_count(launch.conv_n)?,
        )
        .grid((row_blocks, 1, 1))
        .generics(gens(&[BLOCK]))
        .async_on(&stream)
    }
    .map_err(failed("encode"))?;
    Ok(())
}

/// Queues Viterbi decoding on `stream` in a single kernel launch.
///
/// # Safety
/// All pointers must be live device buffers on GPU `device`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode_viterbi(
    u_hat: u64,
    y: u64,
    from_nodes: u64,
    op_by_tonode: u64,
    ip_by_tonode: u64,
    work_f: u64,
    survivor: u64,
    launch: Launch,
    hard: bool,
    terminate: bool,
    device: usize,
    stream: u64,
) -> Result<()> {
    let largest = launch
        .viterbi_work_f_len()
        .max(launch.viterbi_survivor_len())
        .max(launch.rows * launch.num_syms * launch.conv_n);
    launch.check(largest)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let row_blocks = (launch.rows / BLOCK) as u32;
    let hard_i = usize::from(hard);

    // SAFETY: memory and lifetime are guaranteed by the caller.
    let _ = unsafe {
        viterbi_kernel::decode(
            ptr::<f32>(u_hat),
            ptr::<f32>(y),
            ptr::<i32>(from_nodes),
            ptr::<i32>(op_by_tonode),
            ptr::<i32>(ip_by_tonode),
            ptr::<f32>(work_f),
            ptr::<u8>(survivor),
            launch.rows as i32,
            dynamic_count(launch.ns)?,
            dynamic_count(launch.conv_n)?,
            dynamic_count(launch.num_syms)?,
            dynamic_count(i32::from(terminate))?,
        )
        .grid((row_blocks, 1, 1))
        .generics(gens(&[BLOCK, hard_i]))
        .async_on(&stream)
    }
    .map_err(failed("viterbi"))?;
    Ok(())
}

/// Queues BCJR decoding on `stream` in a single kernel launch.
///
/// # Safety
/// All pointers must be live device buffers on GPU `device`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode_bcjr(
    llr: u64,
    y: u64,
    llr_a: u64,
    to_nodes: u64,
    from_nodes: u64,
    op_by_fromnode: u64,
    op_by_tonode: u64,
    ip_by_tonode: u64,
    alpha: u64,
    work_f: u64,
    launch: Launch,
    algorithm: Algorithm,
    terminate: bool,
    device: usize,
    stream: u64,
) -> Result<()> {
    let largest = launch
        .bcjr_alpha_len()
        .max(launch.bcjr_work_f_len())
        .max(launch.rows * launch.num_syms * launch.conv_n);
    launch.check(largest)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let row_blocks = (launch.rows / BLOCK) as u32;
    let alg_i: usize = match algorithm {
        Algorithm::Map => 0,
        Algorithm::Log => 1,
        Algorithm::MaxLog => 2,
    };
    let uniform_init = if algorithm == Algorithm::Map {
        1.0 / launch.ns as f32
    } else {
        (1.0 / launch.ns as f32).ln()
    };

    // SAFETY: memory and lifetime are guaranteed by the caller.
    let _ = unsafe {
        bcjr_kernel::decode(
            ptr::<f32>(llr),
            ptr::<f32>(y),
            ptr::<f32>(llr_a),
            ptr::<i32>(to_nodes),
            ptr::<i32>(from_nodes),
            ptr::<i32>(op_by_fromnode),
            ptr::<i32>(op_by_tonode),
            ptr::<i32>(ip_by_tonode),
            ptr::<f32>(alpha),
            ptr::<f32>(work_f),
            launch.rows as i32,
            dynamic_count(launch.ns)?,
            dynamic_count(launch.conv_n)?,
            dynamic_count(launch.num_syms)?,
            dynamic_count(i32::from(terminate))?,
            uniform_init,
        )
        .grid((row_blocks, 1, 1))
        .generics(gens(&[BLOCK, alg_i]))
        .async_on(&stream)
    }
    .map_err(failed("bcjr"))?;
    Ok(())
}

/// Every convolutional-code kernel variant, for filling the shipped kernel cache.
pub(crate) fn variants() -> Vec<Variant> {
    let mut out = vec![Variant {
        ast: encode_kernel::__module_ast_self,
        module: "encode_kernel",
        function: "encode",
        generics: gens(&[BLOCK]),
        params: Vec::new(),
        scalars: vec!["cw", "bits", "to_nodes", "op_by_fromnode", "rows"],
    }];
    for hard in [0usize, 1] {
        out.push(Variant {
            ast: viterbi_kernel::__module_ast_self,
            module: "viterbi_kernel",
            function: "decode",
            generics: gens(&[BLOCK, hard]),
            params: Vec::new(),
            scalars: vec![
                "u_hat",
                "y",
                "from_nodes",
                "op_by_tonode",
                "ip_by_tonode",
                "work_f",
                "survivor",
                "rows",
            ],
        });
    }
    for alg in [0usize, 1, 2] {
        out.push(Variant {
            ast: bcjr_kernel::__module_ast_self,
            module: "bcjr_kernel",
            function: "decode",
            generics: gens(&[BLOCK, alg]),
            params: Vec::new(),
            scalars: vec![
                "llr",
                "y",
                "llr_a",
                "to_nodes",
                "from_nodes",
                "op_by_fromnode",
                "op_by_tonode",
                "ip_by_tonode",
                "alpha",
                "work_f",
                "rows",
            ],
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_check_rows_states_and_rate() {
        let ok = Launch {
            rows: BLOCK,
            ns: 8,
            conv_n: 2,
            num_syms: 100,
        };
        assert!(ok.check(ok.bcjr_alpha_len()).is_ok());
        assert!(matches!(
            Launch { rows: 0, ..ok }.check(1),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            Launch {
                rows: BLOCK + 1,
                ..ok
            }
            .check(1),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            Launch { ns: 3, ..ok }.check(1),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            Launch { conv_n: 0, ..ok }.check(1),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn shipped_variants_are_registered() {
        assert_eq!(variants().len(), 6);
    }
}

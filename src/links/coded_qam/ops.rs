//! The fused coded-QAM channel operation: `map -> Philox AWGN -> demap`.
//!
//! On CPU it runs the reference version (`channel.rs`) across chunks of
//! symbols with rayon; on GPU it launches the single fused `cutile-rs` kernel
//! in `cuda/`.

use rayon::prelude::*;

use super::channel;
use crate::phy::mapping::Method;
use crate::{Device, Error, Real, Result};

const CPU_CHUNK_SYMBOLS: usize = 256;

/// Maps `[num_symbols, num_bits]` bits (`u8`), adds complex AWGN of variance
/// `no` keyed by `(seed, offset)`, and demaps into `llr` (`[num_symbols, num_bits]`).
///
/// On GPU, `rng` is a `[4]` `u32` device buffer `[seed_lo, seed_hi, offset_lo,
/// offset_hi]` (null on CPU), and `num_symbols` is padded to a multiple of
/// `cuda::BLOCK`.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes above.
#[allow(clippy::too_many_arguments)]
pub unsafe fn map_awgn_demap<T: Real>(
    llr: *mut T,
    bits: *const u8,
    points: *const T,
    rng: *const u32,
    num_symbols: usize,
    num_bits: usize,
    no: f64,
    seed: u64,
    offset: u64,
    method: Method,
    device: Device,
) -> Result<()> {
    if !(1..=16).contains(&num_bits) {
        return Err(Error::Invalid(format!(
            "num_bits_per_symbol must be in 1..=16, got {num_bits}"
        )));
    }
    match device {
        Device::Cpu => {
            if num_symbols == 0 {
                return Ok(());
            }
            let m = 1usize << num_bits;
            // SAFETY: caller guarantees these sizes on CPU.
            let (llr, bits, pts_raw) = unsafe {
                (
                    std::slice::from_raw_parts_mut(llr, num_symbols * num_bits),
                    std::slice::from_raw_parts(bits, num_symbols * num_bits),
                    std::slice::from_raw_parts(points, m * 2),
                )
            };
            let pts: Vec<(f64, f64)> = pts_raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| (c[0].to_f64(), c[1].to_f64()))
                .collect();
            let chunk_bits = CPU_CHUNK_SYMBOLS * num_bits;
            llr.par_chunks_mut(chunk_bits)
                .zip(bits.par_chunks(chunk_bits))
                .enumerate()
                .for_each(|(c_idx, (out_chunk, bit_chunk))| {
                    let sym_off = offset + (c_idx * CPU_CHUNK_SYMBOLS) as u64;
                    let mut wide = vec![0.0; out_chunk.len()];
                    channel::map_awgn_demap(
                        bit_chunk, &pts, num_bits, no, seed, sym_off, method, &mut wide,
                    );
                    for (dst, &v) in out_chunk.iter_mut().zip(&wide) {
                        *dst = T::from_f64(v);
                    }
                });
            Ok(())
        }
        Device::Cuda { index, stream } => {
            if !cfg!(feature = "cuda") {
                return Err(Error::Unsupported(
                    "this build of sionna-rs has no CUDA kernels".into(),
                ));
            }
            if T::NAME != "float32" {
                return Err(Error::Unsupported(format!(
                    "the GPU coded-QAM kernel runs in float32 only, got {}",
                    T::NAME
                )));
            }
            if num_symbols == 0 {
                return Ok(());
            }
            if rng.is_null() {
                return Err(Error::Invalid(
                    "the GPU coded-QAM kernel needs a 4-word rng buffer".into(),
                ));
            }
            #[cfg(feature = "cuda")]
            {
                // SAFETY: forwarded from caller; `T` is `f32`.
                unsafe {
                    super::cuda::map_awgn_demap(
                        llr as u64,
                        bits as u64,
                        points as u64,
                        rng as u64,
                        num_symbols,
                        num_bits,
                        no as f32,
                        method,
                        index,
                        stream,
                    )
                }
            }
            #[cfg(not(feature = "cuda"))]
            unreachable!("refused above without cuda feature: {index} {stream}")
        }
    }
}

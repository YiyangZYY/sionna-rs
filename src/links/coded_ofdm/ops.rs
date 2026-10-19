//! Fused coded-OFDM operations on raw buffers (CPU and CUDA dispatch).

use rayon::prelude::*;

use crate::links::coded_ofdm::channel;
use crate::phy::mapping::Method;
use crate::{Device, Error, Real, Result};

const CPU_CHUNK_SYMBOLS: usize = 256;

/// Maps `bits` (`[num_symbols, num_bits]`), applies per-symbol complex channel
/// `h` (`[num_symbols, 2]`) plus Philox AWGN of variance `no`, and writes
/// demapped LLRs to `llr` (`[num_symbols, num_bits]`).
///
/// # Safety
/// Buffers must be valid on `device` with the sizes above. On GPU, `rng` points
/// to 4 `u32` words `[seed_lo, seed_hi, offset_lo, offset_hi]` and `num_symbols`
/// must be a positive multiple of `crate::cuda::BLOCK`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn map_fading_awgn_demap<T: Real>(
    llr: *mut T,
    bits: *const u8,
    points: *const T,
    h: *const T,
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
    if !(no.is_finite() && no >= 0.0) {
        return Err(Error::Invalid(format!(
            "noise variance must be finite and >= 0, got {no}"
        )));
    }
    match device {
        Device::Cpu => {
            if num_symbols == 0 {
                return Ok(());
            }
            let m = 1usize << num_bits;
            // SAFETY: caller guarantees these sizes on CPU.
            let (llr, bits, pts_raw, h_raw) = unsafe {
                (
                    std::slice::from_raw_parts_mut(llr, num_symbols * num_bits),
                    std::slice::from_raw_parts(bits, num_symbols * num_bits),
                    std::slice::from_raw_parts(points, m * 2),
                    std::slice::from_raw_parts(h, num_symbols * 2),
                )
            };
            let pts: Vec<(f64, f64)> = pts_raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| (c[0].to_f64(), c[1].to_f64()))
                .collect();
            let h_pairs: Vec<(f64, f64)> = h_raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| (c[0].to_f64(), c[1].to_f64()))
                .collect();
            let chunk_bits = CPU_CHUNK_SYMBOLS * num_bits;
            llr.par_chunks_mut(chunk_bits)
                .zip(bits.par_chunks(chunk_bits))
                .zip(h_pairs.par_chunks(CPU_CHUNK_SYMBOLS))
                .enumerate()
                .for_each(|(c_idx, ((out_chunk, bit_chunk), h_chunk))| {
                    let sym_off = offset + (c_idx * CPU_CHUNK_SYMBOLS) as u64;
                    let mut wide = vec![0.0; out_chunk.len()];
                    channel::map_fading_awgn_demap(
                        bit_chunk, &pts, h_chunk, num_bits, no, seed, sym_off, method, &mut wide,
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
                    "coded_ofdm GPU kernel is f32 only, not {}",
                    T::NAME
                )));
            }
            if num_symbols == 0 {
                return Ok(());
            }
            if rng.is_null() {
                return Err(Error::Invalid(
                    "the GPU coded-OFDM kernel needs a 4-word rng buffer".into(),
                ));
            }
            #[cfg(feature = "cuda")]
            {
                // SAFETY: caller guarantees live device pointers on GPU `index`.
                unsafe {
                    crate::links::coded_ofdm::cuda::map_fading_awgn_demap(
                        llr as u64,
                        bits as u64,
                        points as u64,
                        h as u64,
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
            {
                let _ = (rng, index, stream);
                unreachable!("refused above")
            }
        }
    }
}

//! Launching the fused coded-OFDM `map -> h * x + Philox AWGN -> demap` kernel.

mod channel;

use crate::cuda::BLOCK;
use crate::cuda::borrow::context_and_stream;
use crate::cuda::kernel_cache::Variant;
use crate::phy::mapping::Method;
use crate::{Error, Result};
use channel::channel_kernel;
use cutile::cuda_async::device_buffer::DevicePointer;
use cutile::prelude::*;

pub const BITS_PER_SYMBOL: [usize; 4] = [2, 4, 6, 8];

fn ptr<T>(p: u64) -> DevicePointer<T> {
    // SAFETY: address only; the caller guarantees what it points to.
    unsafe { DevicePointer::from_cu_deviceptr(p) }
}

fn gens(parts: &[usize]) -> Vec<String> {
    parts.iter().map(usize::to_string).collect()
}

/// Queues fused `map -> h * x + Philox AWGN -> demap` on `stream` in one launch.
///
/// # Safety
/// Pointers must be live device buffers on GPU `device`:
/// - `llr`: `[num_symbols, num_bits]` `f32`, `num_symbols` a positive multiple of `BLOCK`;
/// - `bits`: `[num_symbols, num_bits]` `u8`;
/// - `points`: `[2^num_bits, 2]` `f32`;
/// - `h`: `[num_symbols, 2]` `f32`;
/// - `rng`: `[4]` `u32` holding `[seed_lo, seed_hi, offset_lo, offset_hi]`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn map_fading_awgn_demap(
    llr: u64,
    bits: u64,
    points: u64,
    h: u64,
    rng: u64,
    num_symbols: usize,
    num_bits: usize,
    no: f32,
    method: Method,
    device: usize,
    stream: u64,
) -> Result<()> {
    if num_symbols == 0 || !num_symbols.is_multiple_of(BLOCK) {
        return Err(Error::Invalid(format!(
            "symbols must be a positive multiple of {BLOCK}, got {num_symbols}"
        )));
    }
    if !BITS_PER_SYMBOL.contains(&num_bits) {
        return Err(Error::Unsupported(format!(
            "coded-OFDM GPU kernel supports 2, 4, 6, or 8 bits per symbol, got {num_bits}"
        )));
    }
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let m = 1usize << num_bits;
    let maxlog = usize::from(method == Method::MaxLog);
    let sigma = no.max(0.0).sqrt();
    let no_clamped = no.max(1e-7);

    // SAFETY: buffers and lifetime are guaranteed by the caller.
    let _ = unsafe {
        channel_kernel::map_fading_awgn_demap(
            ptr::<f32>(llr),
            ptr::<u8>(bits),
            ptr::<f32>(points),
            ptr::<f32>(h),
            ptr::<u32>(rng),
            no_clamped,
            sigma,
        )
        .grid(((num_symbols / BLOCK) as u32, 1, 1))
        .generics(gens(&[BLOCK, num_bits, m, maxlog]))
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("coded_ofdm launch failed: {e:?}")))?;
    Ok(())
}

/// Every coded-OFDM kernel variant for the shipped kernel cache (4 modulations x 2 methods).
pub(crate) fn variants() -> Vec<Variant> {
    let mut out = Vec::new();
    for num_bits in BITS_PER_SYMBOL {
        let m = 1usize << num_bits;
        for maxlog in [0, 1] {
            out.push(Variant {
                ast: channel_kernel::__module_ast_self,
                module: "channel_kernel",
                function: "map_fading_awgn_demap",
                generics: gens(&[BLOCK, num_bits, m, maxlog]),
                params: Vec::new(),
                scalars: vec!["llr", "bits", "points", "h", "rng"],
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_variants_cover_all_modulations_and_methods() {
        assert_eq!(variants().len(), BITS_PER_SYMBOL.len() * 2);
    }
}

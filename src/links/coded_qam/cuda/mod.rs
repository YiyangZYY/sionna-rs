//! Launching the fused coded-QAM map -> channel -> demap kernel on PyTorch's
//! memory and stream.

mod channel;

use crate::cuda::BLOCK;
use crate::cuda::borrow::context_and_stream;
use crate::cuda::kernel_cache::Variant;
use crate::links::coded_qam::channel::Channel;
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

/// Queues fused `map -> Philox channel -> demap` on `stream` in one launch.
///
/// # Safety
/// Pointers must be live device buffers on GPU `device`:
/// - `llr`: `[num_symbols, num_bits]` `f32`, `num_symbols` a positive multiple of `BLOCK`;
/// - `bits`: `[num_symbols, num_bits]` `u8`;
/// - `points`: `[2^num_bits, 2]` `f32`;
/// - `rng`: `[4]` `u32` holding `[seed_lo, seed_hi, offset_lo, offset_hi]`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn map_channel_demap(
    llr: u64,
    bits: u64,
    points: u64,
    rng: u64,
    num_symbols: usize,
    num_bits: usize,
    no: f32,
    method: Method,
    channel: Channel,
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
            "coded-QAM GPU kernel supports 2, 4, 6, or 8 bits per symbol, got {num_bits}"
        )));
    }
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let m = 1usize << num_bits;
    let maxlog = usize::from(method == Method::MaxLog);
    let rayleigh = usize::from(channel == Channel::Rayleigh);
    let sigma = no.max(0.0).sqrt();
    let no_clamped = no.max(1e-7);

    // SAFETY: buffers and lifetime are guaranteed by the caller.
    let _ = unsafe {
        channel_kernel::map_channel_demap(
            ptr::<f32>(llr),
            ptr::<u8>(bits),
            ptr::<f32>(points),
            ptr::<u32>(rng),
            no_clamped,
            sigma,
        )
        .grid(((num_symbols / BLOCK) as u32, 1, 1))
        .generics(gens(&[BLOCK, num_bits, m, maxlog, rayleigh]))
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("coded_qam launch failed: {e:?}")))?;
    Ok(())
}

/// Every coded-QAM kernel variant for the shipped kernel cache (4 modulations
/// x 2 methods x 2 channels).
pub(crate) fn variants() -> Vec<Variant> {
    let mut out = Vec::new();
    for num_bits in BITS_PER_SYMBOL {
        let m = 1usize << num_bits;
        for maxlog in [0, 1] {
            for rayleigh in [0, 1] {
                out.push(Variant {
                    ast: channel_kernel::__module_ast_self,
                    module: "channel_kernel",
                    function: "map_channel_demap",
                    generics: gens(&[BLOCK, num_bits, m, maxlog, rayleigh]),
                    params: Vec::new(),
                    scalars: vec!["llr", "bits", "points", "rng"],
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_variants_cover_all_modulations_methods_and_channels() {
        assert_eq!(variants().len(), BITS_PER_SYMBOL.len() * 2 * 2);
    }
}

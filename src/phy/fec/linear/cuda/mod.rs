//! Launching the OSD decoding kernel on PyTorch's memory and stream.

mod osd;

use crate::{Error, Result};
use cutile::cuda_async::device_buffer::DevicePointer;
use cutile::prelude::*;

use crate::cuda::BLOCK;
use crate::cuda::borrow::context_and_stream;
use crate::cuda::kernel_cache::{Variant, dynamic_count};
use osd::osd_kernel;

/// Maximum OSD order handled by the GPU kernel.
pub const MAX_ORDER: usize = 4;

/// Sizes of one OSD GPU launch.
#[derive(Clone, Copy, Debug)]
pub struct Launch {
    pub rows: usize, // batch padded to a multiple of BLOCK
    pub k: usize,
    pub n: usize,
}

impl Launch {
    pub fn words(&self) -> usize {
        self.n.div_ceil(32)
    }

    /// `i32`s in `work_i`: `((k + 3) * words + k) * rows`.
    pub fn work_i_len(&self) -> usize {
        ((self.k + 3) * self.words() + self.k) * self.rows
    }

    /// `f32`s in `work_f`: `n * rows`.
    pub fn work_f_len(&self) -> usize {
        self.n * self.rows
    }

    fn check(&self, t: usize) -> Result<()> {
        if self.rows == 0 || !self.rows.is_multiple_of(BLOCK) {
            return Err(Error::Invalid(format!(
                "codewords must be a positive multiple of {BLOCK}, got {}",
                self.rows
            )));
        }
        if self.k == 0 || self.k > self.n {
            return Err(Error::Invalid(format!(
                "the generator matrix must be [k, n] with 0 < k <= n, got [{}, {}]",
                self.k, self.n
            )));
        }
        if t > MAX_ORDER {
            return Err(Error::Unsupported(format!(
                "the GPU OSD decoder supports orders up to {MAX_ORDER}, got {t}"
            )));
        }
        let largest = self.work_i_len().max(self.work_f_len());
        if largest > i32::MAX as usize {
            return Err(Error::Unsupported(format!(
                "{} codewords of length {} overflow 32-bit offsets: decode fewer at a time",
                self.rows, self.n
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
    move |e| Error::Cuda(format!("osd {what} launch failed: {e:?}"))
}

/// Queues OSD decoding on `stream` in a single kernel launch.
///
/// # Safety
/// All pointers must be live device buffers on GPU `device`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode_osd(
    c_hat: u64,
    llr: u64,
    order: u64,
    gm: u64,
    work_i: u64,
    work_f: u64,
    launch: Launch,
    t: usize,
    device: usize,
    stream: u64,
) -> Result<()> {
    launch.check(t)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let row_blocks = (launch.rows / BLOCK) as u32;
    let words = launch.words();

    // SAFETY: memory and lifetime are guaranteed by the caller.
    let _ = unsafe {
        osd_kernel::decode(
            ptr::<f32>(c_hat),
            ptr::<f32>(llr),
            ptr::<i32>(order),
            ptr::<u8>(gm),
            ptr::<i32>(work_i),
            ptr::<f32>(work_f),
            launch.rows as i32,
            dynamic_count(launch.k)?,
            dynamic_count(launch.n)?,
            dynamic_count(words)?,
            dynamic_count(t)?,
        )
        .grid((row_blocks, 1, 1))
        .generics(gens(&[BLOCK]))
        .async_on(&stream)
    }
    .map_err(failed("decode"))?;
    Ok(())
}

/// Every OSD kernel variant, for filling the shipped kernel cache.
pub(crate) fn variants() -> Vec<Variant> {
    vec![Variant {
        ast: osd_kernel::__module_ast_self,
        module: "osd_kernel",
        function: "decode",
        generics: gens(&[BLOCK]),
        params: Vec::new(),
        scalars: vec!["c_hat", "llr", "order", "gm", "work_i", "work_f", "rows"],
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_check_rows_dims_and_order() {
        let ok = Launch {
            rows: BLOCK,
            k: 4,
            n: 7,
        };
        assert!(ok.check(4).is_ok());
        assert!(matches!(ok.check(5), Err(Error::Unsupported(_))));
        assert!(matches!(
            Launch { rows: 0, ..ok }.check(1),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            Launch { k: 8, ..ok }.check(1),
            Err(Error::Invalid(_))
        ));
    }

    #[test]
    fn shipped_variants_are_registered() {
        assert_eq!(variants().len(), 1);
    }
}

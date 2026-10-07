//! Launching the demapper kernels on PyTorch's memory and stream.
//!
//! Layouts are those in the header of `../ops.rs`; `n` must be a multiple
//! of [`BLOCK`] (the caller pads) and the number of bits even, up to 8.

mod demap;
mod demap_grad;

use crate::{Error, Result};
use cutile::prelude::*;

use crate::cuda::BLOCK;
use crate::cuda::borrow::{context_and_stream, tensor};
use crate::cuda::kernel_cache::{Variant, rows};

fn generics(num_bits: usize, maxlog: bool) -> Vec<String> {
    let m = 1usize << num_bits;
    vec![
        BLOCK.to_string(),
        num_bits.to_string(),
        m.to_string(),
        u8::from(maxlog).to_string(),
    ]
}

fn check(n: usize, num_bits: usize) -> Result<()> {
    if n == 0 || !n.is_multiple_of(BLOCK) {
        return Err(Error::Invalid(format!(
            "symbols must be a positive multiple of {BLOCK}, got {n}"
        )));
    }
    if !(num_bits.is_multiple_of(2) && (2..=8).contains(&num_bits)) {
        return Err(Error::Unsupported(format!(
            "bits per symbol must be 2, 4, 6 or 8, got {num_bits}"
        )));
    }
    Ok(())
}

/// Queues the LLR kernel on `stream`.
///
/// # Safety
/// The pointers are live `f32` device buffers of the documented sizes on GPU
/// `device`, kept alive by the caller until the stream has run the kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn demap(
    llr: u64,
    y: u64,
    no: u64,
    points: u64,
    n: usize,
    num_bits: usize,
    maxlog: bool,
    device: usize,
    stream: u64,
) -> Result<()> {
    check(n, num_bits)?;
    let (ctx, stream) = context_and_stream(device, stream)?;
    let m = 1 << num_bits;
    // SAFETY: forwarded from the caller.
    let (llr, y, no, points) = unsafe {
        (
            tensor(llr, &[n, num_bits], &ctx),
            tensor(y, &[n, 2], &ctx),
            tensor(no, &[n], &ctx),
            tensor(points, &[m, 2], &ctx),
        )
    };
    // SAFETY: completion is ordered by the stream; memory as above.
    let _ = unsafe {
        demap::demap_kernel::demap(llr.partition([BLOCK, 2]), y, no, points)
            .generics(generics(num_bits, maxlog))
            .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("demap launch failed: {e:?}")))?;
    Ok(())
}

/// Queues the gradient kernel on `stream`.
///
/// # Safety
/// As for [`demap`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn demap_grad(
    grad_y: u64,
    grad_no: u64,
    grad_llr: u64,
    y: u64,
    no: u64,
    points: u64,
    n: usize,
    num_bits: usize,
    maxlog: bool,
    device: usize,
    stream: u64,
) -> Result<()> {
    check(n, num_bits)?;
    let (ctx, stream) = context_and_stream(device, stream)?;
    let m = 1 << num_bits;
    // SAFETY: forwarded from the caller.
    let (grad_y, grad_no, grad_llr, y, no, points) = unsafe {
        (
            tensor(grad_y, &[n, 2], &ctx),
            tensor(grad_no, &[n], &ctx),
            tensor(grad_llr, &[n, num_bits], &ctx),
            tensor(y, &[n, 2], &ctx),
            tensor(no, &[n], &ctx),
            tensor(points, &[m, 2], &ctx),
        )
    };
    // SAFETY: as in `demap`.
    let _ = unsafe {
        demap_grad::demap_grad_kernel::demap_grad(
            grad_y.partition([BLOCK, 2]),
            grad_no.partition([BLOCK]),
            grad_llr,
            y,
            no,
            points,
        )
        .generics(generics(num_bits, maxlog))
        .async_on(&stream)
    }
    .map_err(|e| Error::Cuda(format!("demap_grad launch failed: {e:?}")))?;
    Ok(())
}

/// Every kernel this module launches, for filling the shipped kernel cache:
/// both methods, for 2, 4, 6 and 8 bits per symbol.
pub(crate) fn variants() -> Vec<Variant> {
    let mut out = Vec::new();
    for num_bits in [2, 4, 6, 8] {
        let m = 1 << num_bits;
        for maxlog in [false, true] {
            out.push(Variant {
                ast: demap::demap_kernel::__module_ast_self,
                module: "demap_kernel",
                function: "demap",
                generics: generics(num_bits, maxlog),
                params: vec![
                    ("llr", rows(&[num_bits])),
                    ("y", rows(&[2])),
                    ("no", rows(&[])),
                    ("points", vec![m, 2]),
                ],
                scalars: Vec::new(),
            });
            out.push(Variant {
                ast: demap_grad::demap_grad_kernel::__module_ast_self,
                module: "demap_grad_kernel",
                function: "demap_grad",
                generics: generics(num_bits, maxlog),
                params: vec![
                    ("grad_y", rows(&[2])),
                    ("grad_no", rows(&[])),
                    ("grad_llr", rows(&[num_bits])),
                    ("y", rows(&[2])),
                    ("no", rows(&[])),
                    ("points", vec![m, 2]),
                ],
                scalars: Vec::new(),
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_need_padded_rows_and_even_bits() {
        assert!(check(2 * BLOCK, 4).is_ok());
        for n in [0, BLOCK + 1] {
            assert!(matches!(check(n, 4), Err(Error::Invalid(_))), "{n}");
        }
        for num_bits in [1, 3, 10] {
            assert!(matches!(check(BLOCK, num_bits), Err(Error::Unsupported(_))));
        }
    }

    #[test]
    fn every_shipped_variant_is_one_the_launcher_accepts() {
        // The cache is filled from `variants()`; each must pass `check`, or
        // the wheel would ship kernels no launch can use.
        let variants = variants();
        assert_eq!(variants.len(), 16);
        for v in &variants {
            let num_bits: usize = v.generics[1].parse().unwrap();
            assert!(check(BLOCK, num_bits).is_ok(), "{}", v.function);
        }
    }
}

//! Launching the MIMO detection kernels on PyTorch's memory and stream.

mod ep;
mod kbest;
mod ml;
mod mmse_pic;

use crate::{Error, Result};
use cutile::cuda_async::device_buffer::DevicePointer;
use cutile::prelude::*;

use crate::cuda::BLOCK;
use crate::cuda::borrow::context_and_stream;
use crate::cuda::kernel_cache::{Variant, dynamic_count};
use ep::ep_kernel;
use kbest::kbest_kernel;
use ml::ml_kernel;
use mmse_pic::mmse_pic_kernel;

fn ptr<T>(p: u64) -> DevicePointer<T> {
    // SAFETY: address only; caller guarantees live device memory.
    unsafe { DevicePointer::from_cu_deviceptr(p) }
}

fn gens(parts: &[usize]) -> Vec<String> {
    parts.iter().map(usize::to_string).collect()
}

fn failed<E: std::fmt::Debug>(what: &str) -> impl Fn(E) -> Error + '_ {
    move |e| Error::Cuda(format!("mimo {what} launch failed: {e:?}"))
}

fn check_rows(rows: usize) -> Result<u32> {
    if rows == 0 || !rows.is_multiple_of(BLOCK) {
        return Err(Error::Invalid(format!(
            "batch rows must be a positive multiple of {BLOCK}, got {rows}"
        )));
    }
    Ok((rows / BLOCK) as u32)
}

/// Launches ML detection on `stream`.
///
/// # Safety
/// All pointers must be valid device buffers on GPU `device`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn ml_logits(
    out_logits: u64,
    y: u64,
    h: u64,
    points: u64,
    prior: u64,
    work: u64,
    rows: usize,
    m: usize,
    s: usize,
    p: usize,
    total_vecs: usize,
    maxlog: bool,
    has_prior: bool,
    device: usize,
    stream: u64,
) -> Result<()> {
    let row_blocks = check_rows(rows)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let maxlog_i = usize::from(maxlog);
    let prior_i = usize::from(has_prior);

    let _ = unsafe {
        ml_kernel::detect(
            ptr::<f32>(out_logits),
            ptr::<f32>(y),
            ptr::<f32>(h),
            ptr::<f32>(points),
            ptr::<f32>(prior),
            ptr::<f32>(work),
            rows as i32,
            dynamic_count(m)?,
            dynamic_count(s)?,
            dynamic_count(p)?,
            dynamic_count(total_vecs)?,
        )
        .grid((row_blocks, 1, 1))
        .generics(gens(&[BLOCK, maxlog_i, prior_i]))
        .async_on(&stream)
    }
    .map_err(failed("ml"))?;
    Ok(())
}

/// Launches K-Best tree search on `stream`.
///
/// # Safety
/// All pointers must be valid device buffers on GPU `device`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kbest_search(
    out_dists: u64,
    out_inds: u64,
    y: u64,
    r: u64,
    points: u64,
    work_f: u64,
    work_i: u64,
    rows: usize,
    s: usize,
    k: usize,
    p: usize,
    is_complex: bool,
    device: usize,
    stream: u64,
) -> Result<()> {
    let row_blocks = check_rows(rows)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let cplx_i = usize::from(is_complex);

    let _ = unsafe {
        kbest_kernel::search(
            ptr::<f32>(out_dists),
            ptr::<i32>(out_inds),
            ptr::<f32>(y),
            ptr::<f32>(r),
            ptr::<f32>(points),
            ptr::<f32>(work_f),
            ptr::<i32>(work_i),
            rows as i32,
            dynamic_count(s)?,
            dynamic_count(k)?,
            dynamic_count(p)?,
        )
        .grid((row_blocks, 1, 1))
        .generics(gens(&[BLOCK, cplx_i]))
        .async_on(&stream)
    }
    .map_err(failed("kbest"))?;
    Ok(())
}

/// Launches EP iterative detection on `stream`.
///
/// # Safety
/// All pointers must be valid device buffers on GPU `device`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn ep_loop(
    out_logits: u64,
    h_t_h: u64,
    h_t_y: u64,
    points: u64,
    work: u64,
    rows: usize,
    n: usize,
    p: usize,
    num_iter: usize,
    beta: f32,
    inv_es: f32,
    prec: f32,
    device: usize,
    stream: u64,
) -> Result<()> {
    let row_blocks = check_rows(rows)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;

    let _ = unsafe {
        ep_kernel::detect(
            ptr::<f32>(out_logits),
            ptr::<f32>(h_t_h),
            ptr::<f32>(h_t_y),
            ptr::<f32>(points),
            ptr::<f32>(work),
            rows as i32,
            dynamic_count(n)?,
            dynamic_count(p)?,
            dynamic_count(num_iter)?,
            beta,
            inv_es,
            prec,
        )
        .grid((row_blocks, 1, 1))
        .generics(gens(&[BLOCK]))
        .async_on(&stream)
    }
    .map_err(failed("ep"))?;
    Ok(())
}

/// Launches MMSE-PIC iterative detection on `stream`.
///
/// # Safety
/// All pointers must be valid device buffers on GPU `device`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn mmse_pic_loop(
    out_llr_e: u64,
    y_mf: u64,
    g: u64,
    gr: u64,
    llr_a_init: u64,
    points: u64,
    work: u64,
    rows: usize,
    s: usize,
    num_bits: usize,
    num_iter: usize,
    maxlog: bool,
    epsilon: f32,
    device: usize,
    stream: u64,
) -> Result<()> {
    let row_blocks = check_rows(rows)?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let p = 1usize << num_bits;
    let maxlog_i = usize::from(maxlog);

    let _ = unsafe {
        mmse_pic_kernel::detect(
            ptr::<f32>(out_llr_e),
            ptr::<f32>(y_mf),
            ptr::<f32>(g),
            ptr::<f32>(gr),
            ptr::<f32>(llr_a_init),
            ptr::<f32>(points),
            ptr::<f32>(work),
            rows as i32,
            dynamic_count(s)?,
            dynamic_count(num_bits)?,
            dynamic_count(p)?,
            dynamic_count(num_iter)?,
            epsilon,
        )
        .grid((row_blocks, 1, 1))
        .generics(gens(&[BLOCK, maxlog_i]))
        .async_on(&stream)
    }
    .map_err(failed("mmse_pic"))?;
    Ok(())
}

/// Every MIMO detector kernel variant for the pre-built kernel cache.
pub(crate) fn variants() -> Vec<Variant> {
    let mut out = Vec::new();
    for maxlog in [0usize, 1] {
        for has_prior in [0usize, 1] {
            out.push(Variant {
                ast: ml_kernel::__module_ast_self,
                module: "ml_kernel",
                function: "detect",
                generics: gens(&[BLOCK, maxlog, has_prior]),
                params: Vec::new(),
                scalars: vec!["out_logits", "y", "h", "points", "prior", "work", "rows"],
            });
        }
    }
    for is_complex in [0usize, 1] {
        out.push(Variant {
            ast: kbest_kernel::__module_ast_self,
            module: "kbest_kernel",
            function: "search",
            generics: gens(&[BLOCK, is_complex]),
            params: Vec::new(),
            scalars: vec![
                "out_dists",
                "out_inds",
                "y",
                "r",
                "points",
                "work_f",
                "work_i",
                "rows",
            ],
        });
    }
    out.push(Variant {
        ast: ep_kernel::__module_ast_self,
        module: "ep_kernel",
        function: "detect",
        generics: gens(&[BLOCK]),
        params: Vec::new(),
        scalars: vec!["out_logits", "h_t_h", "h_t_y", "points", "work", "rows"],
    });
    for maxlog in [0usize, 1] {
        out.push(Variant {
            ast: mmse_pic_kernel::__module_ast_self,
            module: "mmse_pic_kernel",
            function: "detect",
            generics: gens(&[BLOCK, maxlog]),
            params: Vec::new(),
            scalars: vec![
                "out_llr_e",
                "y_mf",
                "g",
                "gr",
                "llr_a_init",
                "points",
                "work",
                "rows",
            ],
        });
    }
    out
}

//! MIMO detection operations: CPU reference (rayon + `f64`) and CUDA
//! (`cutile-rs` `f32`) dispatch for ML, K-Best, EP, and MMSE-PIC.

use super::{ep, kbest, ml, mmse_pic};
use crate::{Device, Error, Real, Result};

fn check_cuda<T: Real>(what: &str) -> Result<()> {
    if !cfg!(feature = "cuda") {
        return Err(Error::Unsupported(
            "this build of sionna-rs has no CUDA kernels".into(),
        ));
    }
    if T::NAME != "float32" {
        return Err(Error::Unsupported(format!(
            "the GPU {what} detector runs in float32 only, got {}",
            T::NAME
        )));
    }
    Ok(())
}

/// ML detector: computes `[batch, s, p]` symbol logits.
///
/// # Safety
/// Caller guarantees valid buffers on `device` of the documented sizes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn ml_logits<T: Real>(
    out_logits: *mut T,
    y: *const T,
    h: *const T,
    points: *const T,
    prior: *const T,
    work: *mut T,
    batch: usize,
    m: usize,
    s: usize,
    p: usize,
    maxlog: bool,
    device: Device,
) -> Result<()> {
    if batch == 0 {
        return Ok(());
    }
    let total_vecs = p
        .checked_pow(s as u32)
        .ok_or_else(|| Error::Invalid(format!("p^s overflows usize for p={p}, s={s}")))?;
    match device {
        Device::Cpu => {
            let out_s = unsafe { std::slice::from_raw_parts_mut(out_logits, batch * s * p) };
            let y_s = unsafe { std::slice::from_raw_parts(y, batch * 2 * m) };
            let h_s = unsafe { std::slice::from_raw_parts(h, batch * 2 * m * s) };
            let pts_s = unsafe { std::slice::from_raw_parts(points, 2 * p) };
            let pr_s = if prior.is_null() {
                None
            } else {
                Some(unsafe { std::slice::from_raw_parts(prior, batch * s * p) })
            };
            ml::ml_logits(out_s, y_s, h_s, pts_s, pr_s, batch, m, s, p, maxlog);
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>("ML")?;
            if total_vecs > i32::MAX as usize {
                return Err(Error::Unsupported(format!(
                    "ML total_vecs={total_vecs} overflows i32 on GPU"
                )));
            }
            if work.is_null() {
                return Err(Error::Invalid("GPU ML detector needs a work buffer".into()));
            }
            #[cfg(feature = "cuda")]
            unsafe {
                let has_prior = !prior.is_null();
                // Pass a valid aligned pointer (out_logits) when prior is null so the
                // kernel's pointer hint stays aligned even though it is never read.
                let prior_ptr = if has_prior {
                    prior as u64
                } else {
                    out_logits as u64
                };
                super::cuda::ml_logits(
                    out_logits as u64,
                    y as u64,
                    h as u64,
                    points as u64,
                    prior_ptr,
                    work as u64,
                    batch,
                    m,
                    s,
                    p,
                    total_vecs,
                    maxlog,
                    has_prior,
                    index,
                    stream,
                )
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (index, stream);
                unreachable!()
            }
        }
    }
}

/// K-Best tree search: computes `[batch, k]` distances and `[batch, k, s]` symbol indices.
///
/// # Safety
/// Caller guarantees valid buffers on `device` of the documented sizes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn kbest_search<T: Real>(
    out_dists: *mut T,
    out_inds: *mut i32,
    y: *const T,
    r: *const T,
    points: *const T,
    work_f: *mut T,
    work_i: *mut i32,
    batch: usize,
    s: usize,
    k: usize,
    p: usize,
    is_complex: bool,
    device: Device,
) -> Result<()> {
    if batch == 0 {
        return Ok(());
    }
    let elem = if is_complex { 2 } else { 1 };
    match device {
        Device::Cpu => {
            let d_s = unsafe { std::slice::from_raw_parts_mut(out_dists, batch * k) };
            let i_s = unsafe { std::slice::from_raw_parts_mut(out_inds, batch * k * s) };
            let y_s = unsafe { std::slice::from_raw_parts(y, batch * s * elem) };
            let r_s = unsafe { std::slice::from_raw_parts(r, batch * s * s * elem) };
            let pts_s = unsafe { std::slice::from_raw_parts(points, p * elem) };
            kbest::kbest_search(d_s, i_s, y_s, r_s, pts_s, batch, s, k, p, is_complex);
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>("K-Best")?;
            if work_f.is_null() || work_i.is_null() {
                return Err(Error::Invalid(
                    "GPU K-Best detector needs work buffers".into(),
                ));
            }
            #[cfg(feature = "cuda")]
            unsafe {
                super::cuda::kbest_search(
                    out_dists as u64,
                    out_inds as u64,
                    y as u64,
                    r as u64,
                    points as u64,
                    work_f as u64,
                    work_i as u64,
                    batch,
                    s,
                    k,
                    p,
                    is_complex,
                    index,
                    stream,
                )
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (index, stream);
                unreachable!()
            }
        }
    }
}

/// EP iterative detector: runs `num_iter` iterations and writes `[batch, n, p]` PAM logits.
///
/// # Safety
/// Caller guarantees valid buffers on `device` of the documented sizes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn ep_loop<T: Real>(
    out_logits: *mut T,
    h_t_h: *const T,
    h_t_y: *const T,
    points: *const T,
    work: *mut T,
    batch: usize,
    n: usize,
    p: usize,
    num_iter: usize,
    beta: f64,
    es: f64,
    prec: f64,
    device: Device,
) -> Result<()> {
    if batch == 0 {
        return Ok(());
    }
    match device {
        Device::Cpu => {
            let out_s = unsafe { std::slice::from_raw_parts_mut(out_logits, batch * n * p) };
            let hth_s = unsafe { std::slice::from_raw_parts(h_t_h, batch * n * n) };
            let hty_s = unsafe { std::slice::from_raw_parts(h_t_y, batch * n) };
            let pts_s = unsafe { std::slice::from_raw_parts(points, p) };
            ep::ep_loop(
                out_s, hth_s, hty_s, pts_s, batch, n, p, num_iter, beta, es, prec,
            );
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>("EP")?;
            if work.is_null() {
                return Err(Error::Invalid("GPU EP detector needs a work buffer".into()));
            }
            #[cfg(feature = "cuda")]
            unsafe {
                super::cuda::ep_loop(
                    out_logits as u64,
                    h_t_h as u64,
                    h_t_y as u64,
                    points as u64,
                    work as u64,
                    batch,
                    n,
                    p,
                    num_iter,
                    beta as f32,
                    (1.0 / es) as f32,
                    prec as f32,
                    index,
                    stream,
                )
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (index, stream);
                unreachable!()
            }
        }
    }
}

/// MMSE-PIC iterative detector: runs `num_iter` self-iterations and writes `[batch, s, num_bits]`.
///
/// # Safety
/// Caller guarantees valid buffers on `device` of the documented sizes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn mmse_pic_loop<T: Real>(
    out_llr_e: *mut T,
    y_mf: *const T,
    g: *const T,
    gr: *const T,
    llr_a_init: *const T,
    points: *const T,
    work: *mut T,
    batch: usize,
    s: usize,
    num_bits: usize,
    num_iter: usize,
    maxlog: bool,
    epsilon: f64,
    device: Device,
) -> Result<()> {
    if batch == 0 {
        return Ok(());
    }
    let p = 1usize << num_bits;
    let n = 2 * s;
    match device {
        Device::Cpu => {
            let out_s = unsafe { std::slice::from_raw_parts_mut(out_llr_e, batch * s * num_bits) };
            let ymf_s = unsafe { std::slice::from_raw_parts(y_mf, batch * 2 * s) };
            let g_s = unsafe { std::slice::from_raw_parts(g, batch * 2 * s * s) };
            let gr_s = unsafe { std::slice::from_raw_parts(gr, batch * n * n) };
            let llr_s = unsafe { std::slice::from_raw_parts(llr_a_init, batch * s * num_bits) };
            let pts_s = unsafe { std::slice::from_raw_parts(points, 2 * p) };
            mmse_pic::mmse_pic_loop(
                out_s, ymf_s, g_s, gr_s, llr_s, pts_s, batch, s, num_bits, num_iter, maxlog,
                epsilon,
            );
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>("MMSE-PIC")?;
            if work.is_null() {
                return Err(Error::Invalid(
                    "GPU MMSE-PIC detector needs a work buffer".into(),
                ));
            }
            #[cfg(feature = "cuda")]
            unsafe {
                super::cuda::mmse_pic_loop(
                    out_llr_e as u64,
                    y_mf as u64,
                    g as u64,
                    gr as u64,
                    llr_a_init as u64,
                    points as u64,
                    work as u64,
                    batch,
                    s,
                    num_bits,
                    num_iter,
                    maxlog,
                    epsilon as f32,
                    index,
                    stream,
                )
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (index, stream);
                unreachable!()
            }
        }
    }
}

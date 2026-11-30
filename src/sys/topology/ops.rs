//! Hexagonal-grid wraparound distance operation on raw buffers.
//!
//! On CPU it runs [`super::hex_wraparound_dist_ut`] across UTs with rayon;
//! on a GPU, the fused kernel in `cuda/`.
//!
//! Layouts (all contiguous on `device`, of `T` = `f32` or `f64`):
//! - `out_dist`: `[num_ut, num_bs]`;
//! - `out_pos`: `[num_ut, num_bs, 2]`;
//! - `ut_xy`: `[num_ut, 2]`;
//! - `bs_xy`: `[num_bs, 2]`;
//! - `mirror_offsets`: `[7, 2]`.

use super::{NUM_MIRRORS, hex_wraparound_dist_ut};
use crate::{Device, Error, Real, Result};
use rayon::prelude::*;

/// UTs per rayon task on CPU.
const CPU_CHUNK: usize = 64;

/// Computes `min_dist` (`[num_ut, num_bs]`) and `closest_pos` (`[num_ut, num_bs, 2]`)
/// for `num_ut` UTs and `num_bs` BSs under 7-image hexagonal wraparound.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes in the module header,
/// and the outputs must not overlap the inputs.
#[allow(clippy::too_many_arguments)]
pub unsafe fn hex_wraparound<T: Real>(
    out_dist: *mut T,
    out_pos: *mut T,
    ut_xy: *const T,
    bs_xy: *const T,
    mirror_offsets: *const T,
    num_ut: usize,
    num_bs: usize,
    device: Device,
) -> Result<()> {
    if num_bs == 0 {
        return Err(Error::Invalid("num_bs must be at least 1".into()));
    }
    if num_ut == 0 {
        return Ok(());
    }
    match device {
        Device::Cpu => {
            // SAFETY: the caller guarantees these sizes on the CPU.
            let (out_dist, out_pos, ut_raw, bs_raw, off_raw) = unsafe {
                (
                    std::slice::from_raw_parts_mut(out_dist, num_ut * num_bs),
                    std::slice::from_raw_parts_mut(out_pos, num_ut * num_bs * 2),
                    std::slice::from_raw_parts(ut_xy, num_ut * 2),
                    std::slice::from_raw_parts(bs_xy, num_bs * 2),
                    std::slice::from_raw_parts(mirror_offsets, NUM_MIRRORS * 2),
                )
            };
            let bs_pairs: Vec<(f64, f64)> = bs_raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| (c[0].to_f64(), c[1].to_f64()))
                .collect();
            let mut offsets = [(0.0f64, 0.0f64); NUM_MIRRORS];
            for (dst, src) in offsets.iter_mut().zip(off_raw.as_chunks::<2>().0.iter()) {
                *dst = (src[0].to_f64(), src[1].to_f64());
            }

            out_dist
                .par_chunks_mut(CPU_CHUNK * num_bs)
                .zip(out_pos.par_chunks_mut(CPU_CHUNK * num_bs * 2))
                .enumerate()
                .for_each(|(c, (dist_chunk, pos_chunk))| {
                    let base_ut = c * CPU_CHUNK;
                    let mut d_buf = vec![0.0f64; num_bs];
                    let mut p_buf = vec![(0.0f64, 0.0f64); num_bs];
                    let chunk_uts = dist_chunk.len() / num_bs;
                    for j in 0..chunk_uts {
                        let u = base_ut + j;
                        let ut = (ut_raw[2 * u].to_f64(), ut_raw[2 * u + 1].to_f64());
                        hex_wraparound_dist_ut(ut, &bs_pairs, &offsets, &mut d_buf, &mut p_buf);
                        let d_dst = &mut dist_chunk[j * num_bs..(j + 1) * num_bs];
                        let p_dst = &mut pos_chunk[j * num_bs * 2..(j + 1) * num_bs * 2];
                        for b in 0..num_bs {
                            d_dst[b] = T::from_f64(d_buf[b]);
                            p_dst[2 * b] = T::from_f64(p_buf[b].0);
                            p_dst[2 * b + 1] = T::from_f64(p_buf[b].1);
                        }
                    }
                });
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>()?;
            #[cfg(feature = "cuda")]
            {
                // SAFETY: forwarded from the caller.
                unsafe {
                    super::cuda::hex_wraparound(
                        out_dist as u64,
                        out_pos as u64,
                        ut_xy as u64,
                        bs_xy as u64,
                        mirror_offsets as u64,
                        num_ut,
                        num_bs,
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

fn check_cuda<T: Real>() -> Result<()> {
    if !cfg!(feature = "cuda") {
        return Err(Error::Unsupported(
            "this build of sionna-rs has no CUDA kernels".into(),
        ));
    }
    if T::NAME != "float32" {
        return Err(Error::Unsupported(format!(
            "the GPU hex_wraparound kernel runs in float32 only, got {}",
            T::NAME
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sys::topology::hex_wraparound_dist_sample;

    #[test]
    fn cpu_matches_reference_across_chunks() {
        let num_ut = 2 * CPU_CHUNK + 9;
        let num_bs = 7;
        let ut_pairs: Vec<(f64, f64)> = (0..num_ut)
            .map(|i| ((i as f64 - 60.0) * 7.5, ((i % 13) as f64 - 6.0) * 35.0))
            .collect();
        let bs_pairs: Vec<(f64, f64)> = (0..num_bs)
            .map(|j| (100.0 * (j as f64 - 3.0), 80.0 * ((j % 3) as f64 - 1.0)))
            .collect();
        let offsets = [
            (0.0, 0.0),
            (450.0, 0.0),
            (150.0, 350.0),
            (-300.0, 350.0),
            (-450.0, -175.0),
            (-150.0, -525.0),
            (300.0, -350.0),
        ];

        let flat =
            |ps: &[(f64, f64)]| -> Vec<f64> { ps.iter().flat_map(|&(x, y)| [x, y]).collect() };
        let (ut_f, bs_f, off_f) = (flat(&ut_pairs), flat(&bs_pairs), flat(&offsets));
        let mut out_dist = vec![0.0f64; num_ut * num_bs];
        let mut out_pos = vec![0.0f64; num_ut * num_bs * 2];

        unsafe {
            hex_wraparound(
                out_dist.as_mut_ptr(),
                out_pos.as_mut_ptr(),
                ut_f.as_ptr(),
                bs_f.as_ptr(),
                off_f.as_ptr(),
                num_ut,
                num_bs,
                Device::Cpu,
            )
        }
        .unwrap();

        let (ref_dist, ref_pos) = hex_wraparound_dist_sample(&ut_pairs, &bs_pairs, &offsets);
        assert_eq!(out_dist, ref_dist);
        assert_eq!(out_pos, flat(&ref_pos));
    }

    #[test]
    fn empty_ut_is_no_work() {
        let bs = [0.0f32, 0.0];
        let off = [0.0f32; 14];
        let mut out = [0.0f32; 0];
        unsafe {
            hex_wraparound(
                out.as_mut_ptr(),
                out.as_mut_ptr(),
                std::ptr::null(),
                bs.as_ptr(),
                off.as_ptr(),
                0,
                1,
                Device::Cpu,
            )
        }
        .unwrap();
    }

    #[test]
    fn gpu_refuses_float64_or_missing_cuda() {
        assert!(matches!(check_cuda::<f64>(), Err(Error::Unsupported(_))));
        assert_eq!(check_cuda::<f32>().is_ok(), cfg!(feature = "cuda"));
    }
}

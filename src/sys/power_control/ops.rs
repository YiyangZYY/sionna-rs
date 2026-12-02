//! Power control operations on raw buffers, dispatched to CPU (rayon) or CUDA.
//!
//! Buffer layouts (contiguous, owned by the caller):
//! - `ul_open_loop_pc`:
//!   - `out_tx_power`, `pathloss`, `num_rb`, `alpha`, `p0_dbm`, `ut_max_power_dbm`: `[n]`
//! - `dl_fair_pc`:
//!   - `out_tx_power`, `out_utility`, `pathloss`, `i_plus_n`, `num_re`: `[batch, num_ut]`
//!   - `out_mu_inv`, `bs_max_power_dbm`, `guar_ratio`: `[batch]`

use super::downlink::{FairPowerConfig, downlink_fair_power_control_sample};
use super::uplink::open_loop_uplink_power_control_ut;
use crate::{Device, Error, Real, Result};
use rayon::prelude::*;

/// Elements per rayon task for elementwise uplink power control.
const UL_CPU_CHUNK: usize = 512;

/// Batches per rayon task for downlink fair power control.
const DL_CPU_CHUNK: usize = 16;

fn check_cuda<T: Real>(op: &str) -> Result<()> {
    if !cfg!(feature = "cuda") {
        return Err(Error::Unsupported(
            "this build of sionna-rs has no CUDA kernels".into(),
        ));
    }
    if T::NAME != "float32" {
        return Err(Error::Unsupported(format!(
            "the GPU {op} kernel runs in float32 only, got {}",
            T::NAME
        )));
    }
    Ok(())
}

/// Open-loop uplink power control for `n` users.
///
/// # Safety
/// Every pointer must be valid on `device` for `n` elements of `T`, and
/// `out_tx_power` must not overlap the inputs.
#[allow(clippy::too_many_arguments)]
pub unsafe fn ul_open_loop_pc<T: Real>(
    out_tx_power: *mut T,
    pathloss: *const T,
    num_rb: *const T,
    alpha: *const T,
    p0_dbm: *const T,
    ut_max_power_dbm: *const T,
    n: usize,
    device: Device,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    match device {
        Device::Cpu => {
            // SAFETY: caller guarantees valid slices of length `n` on CPU.
            let (out, pl, rb, a, p0, pmax) = unsafe {
                (
                    std::slice::from_raw_parts_mut(out_tx_power, n),
                    std::slice::from_raw_parts(pathloss, n),
                    std::slice::from_raw_parts(num_rb, n),
                    std::slice::from_raw_parts(alpha, n),
                    std::slice::from_raw_parts(p0_dbm, n),
                    std::slice::from_raw_parts(ut_max_power_dbm, n),
                )
            };
            if n < 32_768 {
                for i in 0..n {
                    let val = open_loop_uplink_power_control_ut(
                        pl[i].to_f64(),
                        rb[i].to_f64(),
                        a[i].to_f64(),
                        p0[i].to_f64(),
                        pmax[i].to_f64(),
                    );
                    out[i] = T::from_f64(val);
                }
            } else {
                out.par_chunks_mut(UL_CPU_CHUNK)
                    .enumerate()
                    .for_each(|(c, chunk)| {
                        let base = c * UL_CPU_CHUNK;
                        for (j, dst) in chunk.iter_mut().enumerate() {
                            let i = base + j;
                            let val = open_loop_uplink_power_control_ut(
                                pl[i].to_f64(),
                                rb[i].to_f64(),
                                a[i].to_f64(),
                                p0[i].to_f64(),
                                pmax[i].to_f64(),
                            );
                            *dst = T::from_f64(val);
                        }
                    });
            }
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>("ul_open_loop_pc")?;
            #[cfg(feature = "cuda")]
            {
                // SAFETY: forwarded from caller.
                unsafe {
                    super::cuda::ul_open_loop_pc(
                        out_tx_power as u64,
                        pathloss as u64,
                        num_rb as u64,
                        alpha as u64,
                        p0_dbm as u64,
                        ut_max_power_dbm as u64,
                        n,
                        index,
                        stream,
                    )
                }
            }
            #[cfg(not(feature = "cuda"))]
            unreachable!("check_cuda refuses every call without cuda: {index} {stream}")
        }
    }
}

/// Alpha-fair downlink power control for `batch` base stations with `num_ut` users each.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes in the module header,
/// and the outputs must not overlap the inputs.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dl_fair_pc<T: Real>(
    out_tx_power: *mut T,
    out_utility: *mut T,
    out_mu_inv: *mut T,
    pathloss: *const T,
    i_plus_n: *const T,
    num_re: *const T,
    bs_max_power_dbm: *const T,
    guar_ratio: *const T,
    batch: usize,
    num_ut: usize,
    fairness: f64,
    cfg: FairPowerConfig,
    device: Device,
) -> Result<()> {
    if fairness.is_nan() || fairness < 0.0 {
        return Err(Error::Invalid(format!(
            "fairness must be non-negative, got {fairness}"
        )));
    }
    if batch == 0 || num_ut == 0 {
        return Ok(());
    }
    match device {
        Device::Cpu => {
            let total = batch * num_ut;
            // SAFETY: caller guarantees valid slices of these sizes on CPU.
            let (out_p, out_u, out_mu, pl, ipn, re, pmax, rho) = unsafe {
                (
                    std::slice::from_raw_parts_mut(out_tx_power, total),
                    std::slice::from_raw_parts_mut(out_utility, total),
                    std::slice::from_raw_parts_mut(out_mu_inv, batch),
                    std::slice::from_raw_parts(pathloss, total),
                    std::slice::from_raw_parts(i_plus_n, total),
                    std::slice::from_raw_parts(num_re, total),
                    std::slice::from_raw_parts(bs_max_power_dbm, batch),
                    std::slice::from_raw_parts(guar_ratio, batch),
                )
            };
            out_p
                .par_chunks_mut(DL_CPU_CHUNK * num_ut)
                .zip(out_u.par_chunks_mut(DL_CPU_CHUNK * num_ut))
                .zip(out_mu.par_chunks_mut(DL_CPU_CHUNK))
                .enumerate()
                .for_each(|(c, ((p_chunk, u_chunk), mu_chunk))| {
                    let mut pl_b = vec![0.0; num_ut];
                    let mut ipn_b = vec![0.0; num_ut];
                    let mut re_b = vec![0.0; num_ut];
                    let mut tx_b = vec![0.0; num_ut];
                    let mut ut_b = vec![0.0; num_ut];

                    for (j, mu_dst) in mu_chunk.iter_mut().enumerate() {
                        let b = c * DL_CPU_CHUNK + j;
                        let off = b * num_ut;
                        for u in 0..num_ut {
                            pl_b[u] = pl[off + u].to_f64();
                            ipn_b[u] = ipn[off + u].to_f64();
                            re_b[u] = re[off + u].to_f64();
                        }
                        let mu = downlink_fair_power_control_sample(
                            &pl_b,
                            &ipn_b,
                            &re_b,
                            pmax[b].to_f64(),
                            rho[b].to_f64(),
                            fairness,
                            cfg,
                            &mut tx_b,
                            &mut ut_b,
                        );
                        *mu_dst = T::from_f64(mu);
                        let local = j * num_ut;
                        for u in 0..num_ut {
                            p_chunk[local + u] = T::from_f64(tx_b[u]);
                            u_chunk[local + u] = T::from_f64(ut_b[u]);
                        }
                    }
                });
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>("dl_fair_pc")?;
            #[cfg(feature = "cuda")]
            {
                // SAFETY: forwarded from caller.
                unsafe {
                    super::cuda::dl_fair_pc(
                        out_tx_power as u64,
                        out_utility as u64,
                        out_mu_inv as u64,
                        pathloss as u64,
                        i_plus_n as u64,
                        num_re as u64,
                        bs_max_power_dbm as u64,
                        guar_ratio as u64,
                        batch,
                        num_ut,
                        fairness as f32,
                        index,
                        stream,
                    )
                }
            }
            #[cfg(not(feature = "cuda"))]
            unreachable!("check_cuda refuses every call without cuda: {index} {stream}")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sys::power_control::{
        downlink_fair_power_control, open_loop_uplink_power_control_ut,
    };

    #[test]
    fn cpu_ul_matches_reference_across_chunks() {
        let n = UL_CPU_CHUNK + 37;
        let pl: Vec<f64> = (0..n)
            .map(|i| 10.0_f64.powf(9.0 + (i % 5) as f64))
            .collect();
        let rb: Vec<f64> = (0..n).map(|i| (i % 10) as f64).collect();
        let alpha = vec![0.8; n];
        let p0 = vec![-90.0; n];
        let pmax = vec![23.0; n];
        let mut out = vec![0.0; n];

        unsafe {
            ul_open_loop_pc(
                out.as_mut_ptr(),
                pl.as_ptr(),
                rb.as_ptr(),
                alpha.as_ptr(),
                p0.as_ptr(),
                pmax.as_ptr(),
                n,
                Device::Cpu,
            )
        }
        .unwrap();

        for i in 0..n {
            let expected =
                open_loop_uplink_power_control_ut(pl[i], rb[i], alpha[i], p0[i], pmax[i]);
            assert_eq!(out[i], expected);
        }
    }

    #[test]
    fn cpu_dl_matches_reference_across_chunks() {
        let batch = DL_CPU_CHUNK + 5;
        let num_ut = 4;
        let mut pl = Vec::with_capacity(batch * num_ut);
        let mut ipn = Vec::with_capacity(batch * num_ut);
        let mut re = Vec::with_capacity(batch * num_ut);
        for b in 0..batch {
            for u in 0..num_ut {
                pl.push(10.0_f64.powf(9.0 + 0.5 * u as f64 + 0.1 * (b % 3) as f64));
                ipn.push(1e-12);
                re.push(if u == 3 && b % 4 == 0 { 0.0 } else { 100.0 });
            }
        }
        let pmax = vec![43.0; batch];
        let rho = vec![0.25; batch];
        let mut out_p = vec![0.0; batch * num_ut];
        let mut out_u = vec![0.0; batch * num_ut];
        let mut out_mu = vec![0.0; batch];

        unsafe {
            dl_fair_pc(
                out_p.as_mut_ptr(),
                out_u.as_mut_ptr(),
                out_mu.as_mut_ptr(),
                pl.as_ptr(),
                ipn.as_ptr(),
                re.as_ptr(),
                pmax.as_ptr(),
                rho.as_ptr(),
                batch,
                num_ut,
                1.0,
                FairPowerConfig::default(),
                Device::Cpu,
            )
        }
        .unwrap();

        for b in 0..batch {
            let off = b * num_ut;
            let (ep, eu, emu) = downlink_fair_power_control(
                &pl[off..off + num_ut],
                &ipn[off..off + num_ut],
                &re[off..off + num_ut],
                pmax[b],
                rho[b],
                1.0,
                FairPowerConfig::default(),
            );
            assert_eq!(&out_p[off..off + num_ut], &ep[..]);
            assert_eq!(&out_u[off..off + num_ut], &eu[..]);
            assert_eq!(out_mu[b], emu);
        }
    }

    #[test]
    fn rejects_negative_fairness_and_f64_on_gpu() {
        let err = unsafe {
            dl_fair_pc::<f64>(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                1,
                2,
                -0.5,
                FairPowerConfig::default(),
                Device::Cpu,
            )
        }
        .unwrap_err();
        assert!(matches!(err, Error::Invalid(_)));
        assert!(matches!(
            check_cuda::<f64>("dl_fair_pc"),
            Err(Error::Unsupported(_))
        ));
    }
}

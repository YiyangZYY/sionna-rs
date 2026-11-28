//! Link adaptation operations on raw buffers, dispatched to CPU (rayon) or CUDA.
//!
//! Buffer layouts (contiguous, owned by the caller):
//! - `illa`:
//!   - `out_mcs`, `out_lowest_mcs`, `num_allocated_re`, `mcs_category`, `mcs_table_index`: `[n]` `i32`
//!   - `sinr_eff`: `[n]` `T`
//!   - `bler_table`: `[num_cat, num_tables, num_mcs, num_cbs, num_snr]` `T`
//! - `illa_select`:
//!   - `out_mcs`, `out_lowest_mcs`, `num_allocated_re`: `[n]` `i32`
//!   - `tbler_per_mcs`: `[n, num_mcs]` `T`
//! - `olla_update`:
//!   - `out_offset`, `out_sinr_eff_db_last`, `out_sinr_eff_lin`, `offset`,
//!     `sinr_eff`, `sinr_eff_db_last`: `[n]` `T`
//!   - `harq_feedback`: `[n]` `i32`

use super::la::{BlerTableGrid, illa_sample, illa_select_from_tbler, olla_update_sample};
use crate::{Device, Error, Real, Result};
use rayon::prelude::*;

/// Elements per rayon task.
const CPU_CHUNK: usize = 256;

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

/// Full inner-loop link adaptation (3GPP 38.214 MCS/TBS + BLER table lookup) for `n` users.
///
/// Currently runs on CPU; CUDA callers should use [`illa_select`] on pre-evaluated TBLER.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes in the module header,
/// and the outputs must not overlap the inputs.
#[allow(clippy::too_many_arguments)]
pub unsafe fn illa<T: Real>(
    out_mcs: *mut i32,
    out_lowest_mcs: *mut i32,
    sinr_eff: *const T,
    num_allocated_re: *const i32,
    mcs_category: *const i32,
    mcs_table_index: *const i32,
    bler_table: *const T,
    grid: BlerTableGrid,
    n: usize,
    bler_target: f64,
    fill_mcs_value: i32,
    transform_precoding: bool,
    pi2bpsk: bool,
    device: Device,
) -> Result<()> {
    if !(0.0 < bler_target && bler_target < 1.0) {
        return Err(Error::Invalid(format!(
            "bler_target must be in (0, 1), got {bler_target}"
        )));
    }
    if n == 0 {
        return Ok(());
    }
    match device {
        Device::Cpu => {
            // SAFETY: caller guarantees valid slices of these sizes on CPU.
            let (out_m, out_l, sinr, re, cat, tbl, table_raw) = unsafe {
                (
                    std::slice::from_raw_parts_mut(out_mcs, n),
                    std::slice::from_raw_parts_mut(out_lowest_mcs, n),
                    std::slice::from_raw_parts(sinr_eff, n),
                    std::slice::from_raw_parts(num_allocated_re, n),
                    std::slice::from_raw_parts(mcs_category, n),
                    std::slice::from_raw_parts(mcs_table_index, n),
                    std::slice::from_raw_parts(bler_table, grid.len()),
                )
            };
            let table_f64: Vec<f64> = table_raw.iter().map(|v| v.to_f64()).collect();
            out_m
                .par_chunks_mut(CPU_CHUNK)
                .zip(out_l.par_chunks_mut(CPU_CHUNK))
                .enumerate()
                .for_each(|(c, (m_chunk, l_chunk))| {
                    let base = c * CPU_CHUNK;
                    for j in 0..m_chunk.len() {
                        let i = base + j;
                        let (m_sel, low) = illa_sample(
                            sinr[i].to_f64(),
                            re[i],
                            cat[i].max(0) as usize,
                            tbl[i].max(0) as usize,
                            &table_f64,
                            grid,
                            bler_target,
                            fill_mcs_value,
                            transform_precoding,
                            pi2bpsk,
                        );
                        m_chunk[j] = m_sel;
                        l_chunk[j] = low;
                    }
                });
            Ok(())
        }
        Device::Cuda { .. } => Err(Error::Unsupported(
            "full table-lookup illa runs on CPU only; use illa_select on GPU".into(),
        )),
    }
}

/// Fused ILLA MCS selection from pre-evaluated `[n, num_mcs]` TBLER values.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes in the module header,
/// and the outputs must not overlap the inputs.
#[allow(clippy::too_many_arguments)]
pub unsafe fn illa_select<T: Real>(
    out_mcs: *mut i32,
    out_lowest_mcs: *mut i32,
    tbler_per_mcs: *const T,
    num_allocated_re: *const i32,
    n: usize,
    num_mcs: usize,
    bler_target: f64,
    fill_mcs_value: i32,
    device: Device,
) -> Result<()> {
    if !(0.0 < bler_target && bler_target < 1.0) {
        return Err(Error::Invalid(format!(
            "bler_target must be in (0, 1), got {bler_target}"
        )));
    }
    if n == 0 {
        return Ok(());
    }
    match device {
        Device::Cpu => {
            // SAFETY: caller guarantees valid slices of these sizes on CPU.
            let (out_m, out_l, tbler, re) = unsafe {
                (
                    std::slice::from_raw_parts_mut(out_mcs, n),
                    std::slice::from_raw_parts_mut(out_lowest_mcs, n),
                    std::slice::from_raw_parts(tbler_per_mcs, n * num_mcs),
                    std::slice::from_raw_parts(num_allocated_re, n),
                )
            };
            out_m
                .par_chunks_mut(CPU_CHUNK)
                .zip(out_l.par_chunks_mut(CPU_CHUNK))
                .enumerate()
                .for_each(|(c, (m_chunk, l_chunk))| {
                    let base = c * CPU_CHUNK;
                    let mut row = vec![0.0; num_mcs];
                    for j in 0..m_chunk.len() {
                        let i = base + j;
                        let off = i * num_mcs;
                        for m in 0..num_mcs {
                            row[m] = tbler[off + m].to_f64();
                        }
                        let (m_sel, low) =
                            illa_select_from_tbler(&row, re[i], bler_target, fill_mcs_value);
                        m_chunk[j] = m_sel;
                        l_chunk[j] = low;
                    }
                });
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>("illa_select")?;
            #[cfg(feature = "cuda")]
            {
                // SAFETY: forwarded from caller.
                unsafe {
                    super::cuda::illa_select(
                        out_mcs as u64,
                        out_lowest_mcs as u64,
                        tbler_per_mcs as u64,
                        num_allocated_re as u64,
                        n,
                        num_mcs,
                        bler_target as f32,
                        fill_mcs_value,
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

/// Fused OLLA state update for `n` users.
///
/// # Safety
/// Every pointer must be valid on `device` for `n` elements (`T` or `i32` as
/// documented in the module header), and the outputs must not overlap the inputs.
#[allow(clippy::too_many_arguments)]
pub unsafe fn olla_update<T: Real>(
    out_offset: *mut T,
    out_sinr_eff_db_last: *mut T,
    out_sinr_eff_lin: *mut T,
    offset: *const T,
    harq_feedback: *const i32,
    sinr_eff: *const T,
    sinr_eff_db_last: *const T,
    n: usize,
    delta_up: f64,
    delta_down: f64,
    offset_min: f64,
    offset_max: f64,
    device: Device,
) -> Result<()> {
    if offset_min > offset_max {
        return Err(Error::Invalid(format!(
            "offset_min ({offset_min}) must not exceed offset_max ({offset_max})"
        )));
    }
    if n == 0 {
        return Ok(());
    }
    match device {
        Device::Cpu => {
            // SAFETY: caller guarantees valid slices of length `n` on CPU.
            let (o_off, o_db, o_lin, off, fb, sinr, db_last) = unsafe {
                (
                    std::slice::from_raw_parts_mut(out_offset, n),
                    std::slice::from_raw_parts_mut(out_sinr_eff_db_last, n),
                    std::slice::from_raw_parts_mut(out_sinr_eff_lin, n),
                    std::slice::from_raw_parts(offset, n),
                    std::slice::from_raw_parts(harq_feedback, n),
                    std::slice::from_raw_parts(sinr_eff, n),
                    std::slice::from_raw_parts(sinr_eff_db_last, n),
                )
            };
            o_off
                .par_chunks_mut(CPU_CHUNK)
                .zip(o_db.par_chunks_mut(CPU_CHUNK))
                .zip(o_lin.par_chunks_mut(CPU_CHUNK))
                .enumerate()
                .for_each(|(c, ((off_chunk, db_chunk), lin_chunk))| {
                    let base = c * CPU_CHUNK;
                    for j in 0..off_chunk.len() {
                        let i = base + j;
                        let (new_off, new_db, new_lin) = olla_update_sample(
                            off[i].to_f64(),
                            fb[i],
                            sinr[i].to_f64(),
                            db_last[i].to_f64(),
                            delta_up,
                            delta_down,
                            offset_min,
                            offset_max,
                        );
                        off_chunk[j] = T::from_f64(new_off);
                        db_chunk[j] = T::from_f64(new_db);
                        lin_chunk[j] = T::from_f64(new_lin);
                    }
                });
            Ok(())
        }
        Device::Cuda { index, stream } => {
            check_cuda::<T>("olla_update")?;
            #[cfg(feature = "cuda")]
            {
                // SAFETY: forwarded from caller.
                unsafe {
                    super::cuda::olla_update(
                        out_offset as u64,
                        out_sinr_eff_db_last as u64,
                        out_sinr_eff_lin as u64,
                        offset as u64,
                        harq_feedback as u64,
                        sinr_eff as u64,
                        sinr_eff_db_last as u64,
                        n,
                        delta_up as f32,
                        delta_down as f32,
                        offset_min as f32,
                        offset_max as f32,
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

    #[test]
    fn cpu_olla_update_matches_reference_across_chunks() {
        let n = CPU_CHUNK + 41;
        let offset: Vec<f64> = (0..n).map(|i| (i as f64 % 11.0) - 5.0).collect();
        let fb: Vec<i32> = (0..n).map(|i| (i % 3) as i32 - 1).collect();
        let sinr: Vec<f64> = (0..n)
            .map(|i| if i % 2 == 0 { 10.0 } else { 0.0 })
            .collect();
        let db_last: Vec<f64> = vec![3.0; n];

        let mut o_off = vec![0.0; n];
        let mut o_db = vec![0.0; n];
        let mut o_lin = vec![0.0; n];

        unsafe {
            olla_update(
                o_off.as_mut_ptr(),
                o_db.as_mut_ptr(),
                o_lin.as_mut_ptr(),
                offset.as_ptr(),
                fb.as_ptr(),
                sinr.as_ptr(),
                db_last.as_ptr(),
                n,
                1.0,
                0.1111111111,
                -20.0,
                20.0,
                Device::Cpu,
            )
        }
        .unwrap();

        for i in 0..n {
            let (e_off, e_db, e_lin) = olla_update_sample(
                offset[i],
                fb[i],
                sinr[i],
                db_last[i],
                1.0,
                0.1111111111,
                -20.0,
                20.0,
            );
            assert_eq!(o_off[i], e_off);
            assert_eq!(o_db[i], e_db);
            assert_eq!(o_lin[i], e_lin);
        }
    }

    #[test]
    fn cpu_illa_select_matches_reference_across_chunks() {
        let n = CPU_CHUNK + 13;
        let num_mcs = 5;
        let mut tbler = Vec::with_capacity(n * num_mcs);
        let mut re = Vec::with_capacity(n);
        for i in 0..n {
            re.push(if i % 5 == 0 { 0 } else { 120 });
            tbler.push(f64::INFINITY);
            tbler.push(0.02);
            tbler.push(if i % 2 == 0 { 0.08 } else { 0.20 });
            tbler.push(0.35);
            tbler.push(0.90);
        }
        let mut out_m = vec![0i32; n];
        let mut out_l = vec![0i32; n];

        unsafe {
            illa_select(
                out_m.as_mut_ptr(),
                out_l.as_mut_ptr(),
                tbler.as_ptr(),
                re.as_ptr(),
                n,
                num_mcs,
                0.10,
                0,
                Device::Cpu,
            )
        }
        .unwrap();

        for i in 0..n {
            let (em, el) =
                illa_select_from_tbler(&tbler[i * num_mcs..(i + 1) * num_mcs], re[i], 0.10, 0);
            assert_eq!(out_m[i], em);
            assert_eq!(out_l[i], el);
        }
    }

    #[test]
    fn validates_bounds_and_cuda_dtype() {
        let err = unsafe {
            olla_update::<f64>(
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                1,
                1.0,
                0.1,
                10.0,
                -10.0,
                Device::Cpu,
            )
        }
        .unwrap_err();
        assert!(matches!(err, Error::Invalid(_)));
        assert!(matches!(
            check_cuda::<f64>("olla_update"),
            Err(Error::Unsupported(_))
        ));
    }
}

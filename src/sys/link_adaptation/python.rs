//! `_native.sys.link_adaptation`: ILLA and OLLA operations (`ops.rs`).
//! Pointers are PyTorch's `data_ptr()`; layouts are in the header of `ops.rs`.

use super::la::BlerTableGrid;
use super::ops;
use crate::python::{device, py_err};
use crate::{Device, Real, Result};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(illa, m)?)?;
    m.add_function(wrap_pyfunction!(illa_select, m)?)?;
    m.add_function(wrap_pyfunction!(olla_update, m)?)
}

/// Full inner-loop link adaptation (3GPP 38.214 + BLER table lookup) into `(out_mcs, out_lowest_mcs)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn illa(
    py: Python<'_>,
    out_mcs: usize,
    out_lowest_mcs: usize,
    sinr_eff: usize,
    num_allocated_re: usize,
    mcs_category: usize,
    mcs_table_index: usize,
    bler_table: usize,
    num_cat: usize,
    num_tables: usize,
    num_mcs: usize,
    num_cbs: usize,
    num_snr: usize,
    snr_db_min: f64,
    snr_db_delta: f64,
    cbs_min: f64,
    cbs_delta: f64,
    n: usize,
    bler_target: f64,
    fill_mcs_value: i32,
    transform_precoding: bool,
    pi2bpsk: bool,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    let grid = BlerTableGrid {
        num_cat,
        num_tables,
        num_mcs,
        num_cbs,
        num_snr,
        snr_db_min,
        snr_db_delta,
        cbs_min,
        cbs_delta,
    };
    fn run<T: Real>(
        p: [usize; 7],
        grid: BlerTableGrid,
        n: usize,
        bler_target: f64,
        fill_mcs_value: i32,
        transform_precoding: bool,
        pi2bpsk: bool,
        device: Device,
    ) -> Result<()> {
        // SAFETY: `sionna_rs._ops.sys.link_adaptation` passes live, contiguous tensors.
        unsafe {
            ops::illa(
                p[0] as *mut i32,
                p[1] as *mut i32,
                p[2] as *const T,
                p[3] as *const i32,
                p[4] as *const i32,
                p[5] as *const i32,
                p[6] as *const T,
                grid,
                n,
                bler_target,
                fill_mcs_value,
                transform_precoding,
                pi2bpsk,
                device,
            )
        }
    }
    let p = [
        out_mcs,
        out_lowest_mcs,
        sinr_eff,
        num_allocated_re,
        mcs_category,
        mcs_table_index,
        bler_table,
    ];
    let result = match dtype {
        "float32" => py.detach(|| {
            run::<f32>(
                p,
                grid,
                n,
                bler_target,
                fill_mcs_value,
                transform_precoding,
                pi2bpsk,
                device,
            )
        }),
        "float64" => py.detach(|| {
            run::<f64>(
                p,
                grid,
                n,
                bler_target,
                fill_mcs_value,
                transform_precoding,
                pi2bpsk,
                device,
            )
        }),
        other => return Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    };
    result.map_err(py_err)
}

/// Fused ILLA MCS selection from `[n, num_mcs]` TBLER into `(out_mcs, out_lowest_mcs)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn illa_select(
    py: Python<'_>,
    out_mcs: usize,
    out_lowest_mcs: usize,
    tbler_per_mcs: usize,
    num_allocated_re: usize,
    n: usize,
    num_mcs: usize,
    bler_target: f64,
    fill_mcs_value: i32,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    fn run<T: Real>(
        p: [usize; 4],
        n: usize,
        num_mcs: usize,
        bler_target: f64,
        fill_mcs_value: i32,
        device: Device,
    ) -> Result<()> {
        // SAFETY: `sionna_rs._ops.sys.link_adaptation` passes live, contiguous tensors.
        unsafe {
            ops::illa_select(
                p[0] as *mut i32,
                p[1] as *mut i32,
                p[2] as *const T,
                p[3] as *const i32,
                n,
                num_mcs,
                bler_target,
                fill_mcs_value,
                device,
            )
        }
    }
    let p = [out_mcs, out_lowest_mcs, tbler_per_mcs, num_allocated_re];
    let result = match dtype {
        "float32" => py.detach(|| run::<f32>(p, n, num_mcs, bler_target, fill_mcs_value, device)),
        "float64" => py.detach(|| run::<f64>(p, n, num_mcs, bler_target, fill_mcs_value, device)),
        other => return Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    };
    result.map_err(py_err)
}

/// Fused OLLA state update into `(out_offset, out_sinr_eff_db_last, out_sinr_eff_lin)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn olla_update(
    py: Python<'_>,
    out_offset: usize,
    out_sinr_eff_db_last: usize,
    out_sinr_eff_lin: usize,
    offset: usize,
    harq_feedback: usize,
    sinr_eff: usize,
    sinr_eff_db_last: usize,
    n: usize,
    delta_up: f64,
    delta_down: f64,
    offset_min: f64,
    offset_max: f64,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    fn run<T: Real>(
        p: [usize; 7],
        n: usize,
        delta_up: f64,
        delta_down: f64,
        offset_min: f64,
        offset_max: f64,
        device: Device,
    ) -> Result<()> {
        // SAFETY: `sionna_rs._ops.sys.link_adaptation` passes live, contiguous tensors.
        unsafe {
            ops::olla_update(
                p[0] as *mut T,
                p[1] as *mut T,
                p[2] as *mut T,
                p[3] as *const T,
                p[4] as *const i32,
                p[5] as *const T,
                p[6] as *const T,
                n,
                delta_up,
                delta_down,
                offset_min,
                offset_max,
                device,
            )
        }
    }
    let p = [
        out_offset,
        out_sinr_eff_db_last,
        out_sinr_eff_lin,
        offset,
        harq_feedback,
        sinr_eff,
        sinr_eff_db_last,
    ];
    let result = match dtype {
        "float32" => {
            py.detach(|| run::<f32>(p, n, delta_up, delta_down, offset_min, offset_max, device))
        }
        "float64" => {
            py.detach(|| run::<f64>(p, n, delta_up, delta_down, offset_min, offset_max, device))
        }
        other => return Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    };
    result.map_err(py_err)
}

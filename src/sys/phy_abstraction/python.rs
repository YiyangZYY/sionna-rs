//! `_native.sys.phy_abstraction`: BLER table lookup and TB BLER (`ops.rs`).
//! Pointers are PyTorch's `data_ptr()`; layouts are in the header of `ops.rs`.

use super::ops;
use super::{BlerGrid, BlerTableShape};
use crate::python::{device, py_err};
use crate::{Device, Real, Result};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(phy_get_bler, m)?)
}

/// Computes `cbler` and `tbler` into `out_cbler` and `out_tbler`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn phy_get_bler(
    py: Python<'_>,
    out_cbler: usize,
    out_tbler: usize,
    mcs_index: usize,
    mcs_table_index: usize,
    mcs_category: usize,
    cb_size: usize,
    num_cb: usize,
    sinr_eff: usize,
    bler_table: usize,
    n: usize,
    num_cat: usize,
    num_tables: usize,
    num_mcs: usize,
    num_cbs: usize,
    num_snr: usize,
    snr_min: f64,
    snr_delta: f64,
    cbs_min: f64,
    cbs_delta: f64,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    let table_shape = BlerTableShape {
        num_cat,
        num_tables,
        num_mcs,
        num_cbs,
        num_snr,
    };
    let grid = BlerGrid {
        snr_min,
        snr_delta,
        cbs_min,
        cbs_delta,
    };
    fn run<T: Real>(
        p: [usize; 9],
        n: usize,
        table_shape: BlerTableShape,
        grid: BlerGrid,
        device: Device,
    ) -> Result<()> {
        // SAFETY: `sionna_rs._ops.sys.phy_abstraction` passes live, contiguous
        // tensors of these sizes, dtype and device, and keeps them alive.
        unsafe {
            ops::phy_get_bler(
                p[0] as *mut T,
                p[1] as *mut T,
                p[2] as *const i32,
                p[3] as *const i32,
                p[4] as *const i32,
                p[5] as *const i32,
                p[6] as *const i32,
                p[7] as *const T,
                p[8] as *const T,
                n,
                table_shape,
                grid,
                device,
            )
        }
    }
    let p = [
        out_cbler,
        out_tbler,
        mcs_index,
        mcs_table_index,
        mcs_category,
        cb_size,
        num_cb,
        sinr_eff,
        bler_table,
    ];
    let result = match dtype {
        "float32" => py.detach(|| run::<f32>(p, n, table_shape, grid, device)),
        "float64" => py.detach(|| run::<f64>(p, n, table_shape, grid, device)),
        other => return Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    };
    result.map_err(py_err)
}

//! `_native.sys.metrics`: fused serving-BS and geometry SIR/SINR (`ops.rs`).
//! Pointers are PyTorch's `data_ptr()`; layouts are in the header of `ops.rs`.

use super::ops;
use crate::python::{device, py_err};
use crate::{Device, Real, Result};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(geometry_sinr, m)?)
}

/// Computes `(serving_idx, sir_or_sinr_db)` into `out_serving` and `out_sinr_db`.
/// Pass `noise_power_dbm = 0` for SIR (no thermal noise).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn geometry_sinr(
    py: Python<'_>,
    out_serving: usize,
    out_sinr_db: usize,
    rx_power_dbm: usize,
    noise_power_dbm: usize,
    n: usize,
    num_bs: usize,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    fn run<T: Real>(p: [usize; 4], n: usize, num_bs: usize, device: Device) -> Result<()> {
        // SAFETY: `sionna_rs._ops.sys.metrics` passes live, contiguous tensors
        // of these sizes, dtype and device (or 0 for null noise), and keeps
        // them alive for the call.
        unsafe {
            ops::geometry_sinr(
                p[0] as *mut i32,
                p[1] as *mut T,
                p[2] as *const T,
                p[3] as *const T,
                n,
                num_bs,
                device,
            )
        }
    }
    let p = [out_serving, out_sinr_db, rx_power_dbm, noise_power_dbm];
    let result = match dtype {
        "float32" => py.detach(|| run::<f32>(p, n, num_bs, device)),
        "float64" => py.detach(|| run::<f64>(p, n, num_bs, device)),
        other => return Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    };
    result.map_err(py_err)
}

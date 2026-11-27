//! `_native.sys.effective_sinr`: EESM effective SINR (`ops.rs`).
//! Pointers are PyTorch's `data_ptr()`; layouts are in the header of `ops.rs`.

use super::ops::{self, EesmShape};
use crate::python::{device, py_err};
use crate::{Device, Real, Result};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(eesm, m)?)
}

/// Computes EESM effective SINR into `sinr_eff`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn eesm(
    py: Python<'_>,
    sinr_eff: usize,
    sinr: usize,
    beta: usize,
    batch: usize,
    num_re: usize,
    sinr_eff_min: f64,
    sinr_eff_max: f64,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    let shape = EesmShape { batch, num_re };
    fn run<T: Real>(
        p: [usize; 3],
        shape: EesmShape,
        sinr_eff_min: f64,
        sinr_eff_max: f64,
        device: Device,
    ) -> Result<()> {
        // SAFETY: `sionna_rs._ops.sys.effective_sinr` passes live, contiguous
        // tensors of these sizes, dtype and device, and keeps them alive.
        unsafe {
            ops::eesm(
                p[0] as *mut T,
                p[1] as *const T,
                p[2] as *const T,
                shape,
                sinr_eff_min,
                sinr_eff_max,
                device,
            )
        }
    }
    let p = [sinr_eff, sinr, beta];
    let result = match dtype {
        "float32" => py.detach(|| run::<f32>(p, shape, sinr_eff_min, sinr_eff_max, device)),
        "float64" => py.detach(|| run::<f64>(p, shape, sinr_eff_min, sinr_eff_max, device)),
        other => return Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    };
    result.map_err(py_err)
}

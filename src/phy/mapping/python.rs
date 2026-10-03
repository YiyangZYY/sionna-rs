//! `_native.phy.mapping`: the demapper and its gradients (`ops.rs`). Pointers
//! are PyTorch's `data_ptr()`; layouts are in the header of `ops.rs`.

use super::Method;
use super::ops::{self, DemapShape};
use crate::python::{device, py_err};
use crate::{Device, Real, Result};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(demap, m)?)?;
    m.add_function(wrap_pyfunction!(demap_grad, m)?)
}

fn method(maxlog: bool) -> Method {
    if maxlog { Method::MaxLog } else { Method::App }
}

/// LLRs into `llr`. On a GPU it returns once the kernel is queued.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn demap(
    py: Python<'_>,
    llr: usize,
    y: usize,
    no: usize,
    points: usize,
    n: usize,
    num_bits: usize,
    maxlog: bool,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    let shape = DemapShape { n, num_bits };
    fn run<T: Real>(
        p: [usize; 4],
        shape: DemapShape,
        method: Method,
        device: Device,
    ) -> Result<()> {
        // SAFETY: `sionna_rs._ops.phy.mapping` passes live, contiguous tensors
        // of these sizes, dtype and device, and keeps them alive for the call.
        unsafe {
            ops::demap(
                p[0] as *mut T,
                p[1] as *const T,
                p[2] as *const T,
                p[3] as *const T,
                shape,
                method,
                device,
            )
        }
    }
    let p = [llr, y, no, points];
    let method = method(maxlog);
    let result = match dtype {
        "float32" => py.detach(|| run::<f32>(p, shape, method, device)),
        "float64" => py.detach(|| run::<f64>(p, shape, method, device)),
        other => return Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    };
    result.map_err(py_err)
}

/// The gradients with respect to `y` and `no`, into `grad_y` and `grad_no`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn demap_grad(
    py: Python<'_>,
    grad_y: usize,
    grad_no: usize,
    grad_llr: usize,
    y: usize,
    no: usize,
    points: usize,
    n: usize,
    num_bits: usize,
    maxlog: bool,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    let shape = DemapShape { n, num_bits };
    fn run<T: Real>(
        p: [usize; 6],
        shape: DemapShape,
        method: Method,
        device: Device,
    ) -> Result<()> {
        // SAFETY: as in `demap`.
        unsafe {
            ops::demap_grad(
                p[0] as *mut T,
                p[1] as *mut T,
                p[2] as *const T,
                p[3] as *const T,
                p[4] as *const T,
                p[5] as *const T,
                shape,
                method,
                device,
            )
        }
    }
    let p = [grad_y, grad_no, grad_llr, y, no, points];
    let method = method(maxlog);
    let result = match dtype {
        "float32" => py.detach(|| run::<f32>(p, shape, method, device)),
        "float64" => py.detach(|| run::<f64>(p, shape, method, device)),
        other => return Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    };
    result.map_err(py_err)
}

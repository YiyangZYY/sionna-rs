//! `_native.sys.topology`: hexagonal-grid wraparound distance (`ops.rs`).
//! Pointers are PyTorch's `data_ptr()`; layouts are in the header of `ops.rs`.

use super::ops;
use crate::python::{device, py_err};
use crate::{Device, Real, Result};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hex_wraparound, m)?)
}

/// Computes `min_dist` and `closest_pos` into `out_dist` and `out_pos`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn hex_wraparound(
    py: Python<'_>,
    out_dist: usize,
    out_pos: usize,
    ut_xy: usize,
    bs_xy: usize,
    mirror_offsets: usize,
    num_ut: usize,
    num_bs: usize,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    fn run<T: Real>(p: [usize; 5], num_ut: usize, num_bs: usize, device: Device) -> Result<()> {
        // SAFETY: `sionna_rs._ops.sys.topology` passes live, contiguous tensors
        // of these sizes, dtype and device, and keeps them alive for the call.
        unsafe {
            ops::hex_wraparound(
                p[0] as *mut T,
                p[1] as *mut T,
                p[2] as *const T,
                p[3] as *const T,
                p[4] as *const T,
                num_ut,
                num_bs,
                device,
            )
        }
    }
    let p = [out_dist, out_pos, ut_xy, bs_xy, mirror_offsets];
    let result = match dtype {
        "float32" => py.detach(|| run::<f32>(p, num_ut, num_bs, device)),
        "float64" => py.detach(|| run::<f64>(p, num_ut, num_bs, device)),
        other => return Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    };
    result.map_err(py_err)
}

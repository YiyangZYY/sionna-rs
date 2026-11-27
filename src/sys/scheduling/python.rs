//! `_native.sys.scheduling`: proportional-fair SU-MIMO scheduler (`ops.rs`).
//! Pointers are PyTorch's `data_ptr()`; layouts are in the header of `ops.rs`.

use super::ops::{self, PfShape};
use crate::python::{device, py_err};
use crate::{Device, Real, Result};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pf_schedule_sumimo, m)?)
}

/// Runs proportional-fair SU-MIMO scheduling into `is_scheduled`,
/// `rate_achieved_past_out`, and `pf_metric`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn pf_schedule_sumimo(
    py: Python<'_>,
    is_scheduled: usize,
    rate_achieved_past_out: usize,
    pf_metric: usize,
    rate_last_slot: usize,
    rate_achievable_curr_slot: usize,
    rate_achieved_past_in: usize,
    batch: usize,
    num_ofdm_sym: usize,
    num_subcarriers: usize,
    num_ut: usize,
    num_streams_per_ut: usize,
    beta: f64,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    let shape = PfShape {
        batch,
        num_ofdm_sym,
        num_subcarriers,
        num_ut,
        num_streams_per_ut,
    };
    fn run<T: Real>(p: [usize; 6], shape: PfShape, beta: f64, device: Device) -> Result<()> {
        // SAFETY: `sionna_rs._ops.sys.scheduling` passes live, contiguous
        // tensors of these sizes, dtype and device, and keeps them alive.
        unsafe {
            ops::pf_schedule_sumimo(
                p[0] as *mut u8,
                p[1] as *mut T,
                p[2] as *mut T,
                p[3] as *const T,
                p[4] as *const T,
                p[5] as *const T,
                shape,
                beta,
                device,
            )
        }
    }
    let p = [
        is_scheduled,
        rate_achieved_past_out,
        pf_metric,
        rate_last_slot,
        rate_achievable_curr_slot,
        rate_achieved_past_in,
    ];
    let result = match dtype {
        "float32" => py.detach(|| run::<f32>(p, shape, beta, device)),
        "float64" => py.detach(|| run::<f64>(p, shape, beta, device)),
        other => return Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    };
    result.map_err(py_err)
}

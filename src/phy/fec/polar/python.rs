//! `_native.phy.fec.polar`: SC, Fast-SCL and BP decoding (`ops.rs`). Pointers
//! are PyTorch's `data_ptr()`; layouts are in the header of `ops.rs`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::ops::{self, DecodeShape};
use crate::python::{device, py_err};
use crate::{Device, Real, Result};

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decode_sc, m)?)?;
    m.add_function(wrap_pyfunction!(decode_scl, m)?)?;
    m.add_function(wrap_pyfunction!(decode_bp, m)?)
}

/// Runs `run::<T>` for PyTorch's dtype name, without the GIL.
fn by_dtype(
    py: Python<'_>,
    dtype: &str,
    run32: impl FnOnce() -> Result<()> + Send,
    run64: impl FnOnce() -> Result<()> + Send,
) -> PyResult<()> {
    let result = match dtype {
        "float32" => py.detach(run32),
        "float64" => py.detach(run64),
        other => return Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    };
    result.map_err(py_err)
}

/// SC-decodes a batch into `u_hat`; `work` is 0 on CPU.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (u_hat, llr, frozen, work, batch, n, llr_max, dtype, device_type, device_index, stream))]
fn decode_sc(
    py: Python<'_>,
    u_hat: usize,
    llr: usize,
    frozen: usize,
    work: usize,
    batch: usize,
    n: usize,
    llr_max: f64,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    let shape = DecodeShape { batch, n };
    fn run<T: Real>(p: [usize; 4], shape: DecodeShape, llr_max: f64, device: Device) -> Result<()> {
        // SAFETY: `sionna_rs._ops.phy.fec.polar` passes live, contiguous tensors
        // of these sizes, dtype and device, and keeps them alive for the call.
        unsafe {
            ops::decode_sc(
                p[0] as *mut T,
                p[1] as *const T,
                p[2] as *const u8,
                p[3] as *mut T,
                shape,
                llr_max,
                device,
            )
        }
    }
    let p = [u_hat, llr, frozen, work];
    by_dtype(
        py,
        dtype,
        || run::<f32>(p, shape, llr_max, device),
        || run::<f64>(p, shape, llr_max, device),
    )
}

/// Fast-SCL-decodes a batch into `u_hat` (`uint8`) and `pm`; `tape` and `work`
/// are 0 on CPU.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (u_hat, pm, llr, frozen, tape, tape_len, work, batch, n, list_size, llr_max,
                    dtype, device_type, device_index, stream))]
fn decode_scl(
    py: Python<'_>,
    u_hat: usize,
    pm: usize,
    llr: usize,
    frozen: usize,
    tape: usize,
    tape_len: usize,
    work: usize,
    batch: usize,
    n: usize,
    list_size: usize,
    llr_max: f64,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    let shape = DecodeShape { batch, n };
    fn run<T: Real>(
        p: [usize; 6],
        tape_len: usize,
        shape: DecodeShape,
        list_size: usize,
        llr_max: f64,
        device: Device,
    ) -> Result<()> {
        // SAFETY: as for `decode_sc`.
        unsafe {
            ops::decode_scl(
                p[0] as *mut u8,
                p[1] as *mut T,
                p[2] as *const T,
                p[3] as *const u8,
                p[4] as *const i32,
                tape_len,
                p[5] as *mut T,
                shape,
                list_size,
                llr_max,
                device,
            )
        }
    }
    let p = [u_hat, pm, llr, frozen, tape, work];
    by_dtype(
        py,
        dtype,
        || run::<f32>(p, tape_len, shape, list_size, llr_max, device),
        || run::<f64>(p, tape_len, shape, list_size, llr_max, device),
    )
}

/// BP-decodes a batch into `u_llr`; `work` is 0 on CPU.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (u_llr, llr, frozen, work, batch, n, num_iter, llr_max, dtype, device_type,
                    device_index, stream))]
fn decode_bp(
    py: Python<'_>,
    u_llr: usize,
    llr: usize,
    frozen: usize,
    work: usize,
    batch: usize,
    n: usize,
    num_iter: usize,
    llr_max: f64,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    let shape = DecodeShape { batch, n };
    fn run<T: Real>(
        p: [usize; 4],
        shape: DecodeShape,
        num_iter: usize,
        llr_max: f64,
        device: Device,
    ) -> Result<()> {
        // SAFETY: as for `decode_sc`.
        unsafe {
            ops::decode_bp(
                p[0] as *mut T,
                p[1] as *const T,
                p[2] as *const u8,
                p[3] as *mut T,
                shape,
                num_iter,
                llr_max,
                device,
            )
        }
    }
    let p = [u_llr, llr, frozen, work];
    by_dtype(
        py,
        dtype,
        || run::<f32>(p, shape, num_iter, llr_max, device),
        || run::<f64>(p, shape, num_iter, llr_max, device),
    )
}

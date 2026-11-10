//! `_native.phy.fec.linear`: ordered-statistics decoding (`ops.rs`). Pointers
//! are PyTorch's `data_ptr()`; layouts are in the header of `ops.rs`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::ops::{self, OsdShape};
use crate::python::{device, py_err};
use crate::{Device, Real, Result};

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decode_osd, m)?)
}

/// OSD-decodes a batch into the `[batch, n]` codewords `c_hat`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (c_hat, llr, gm, order, work_i, work_f, batch, k, n, t, dtype, device_type,
                    device_index, stream))]
fn decode_osd(
    py: Python<'_>,
    c_hat: usize,
    llr: usize,
    gm: usize,
    order: usize,
    work_i: usize,
    work_f: usize,
    batch: usize,
    k: usize,
    n: usize,
    t: usize,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    let shape = OsdShape { batch, k, n };
    fn run<T: Real>(p: [usize; 6], shape: OsdShape, t: usize, device: Device) -> Result<()> {
        // SAFETY: `sionna_rs._ops.phy.fec.linear` passes live, contiguous
        // tensors of these sizes, dtype and device, and keeps them alive.
        unsafe {
            ops::decode_osd(
                p[0] as *mut T,
                p[1] as *const T,
                p[2] as *const u8,
                p[3] as *const i32,
                p[4] as *mut i32,
                p[5] as *mut T,
                shape,
                t,
                device,
            )
        }
    }
    let p = [c_hat, llr, gm, order, work_i, work_f];
    let result = match dtype {
        "float32" => py.detach(|| run::<f32>(p, shape, t, device)),
        "float64" => py.detach(|| run::<f64>(p, shape, t, device)),
        other => return Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    };
    result.map_err(py_err)
}

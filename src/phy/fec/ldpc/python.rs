//! `_native.phy.fec.ldpc`: flooding belief-propagation decoding (`ops.rs`).
//! Pointers are PyTorch's `data_ptr()`; layouts are in the header of `ops.rs`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::ops::{self, DecodeShape};
use super::{CheckNodeRule, Options};
use crate::python::{device, py_err};
use crate::{Device, Real, Result};

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(decode, m)?)
}

/// The check-node rule from its Sionna name.
fn rule(name: &str) -> PyResult<CheckNodeRule> {
    match name {
        "boxplus-phi" => Ok(CheckNodeRule::BoxplusPhi),
        "boxplus" => Ok(CheckNodeRule::Boxplus),
        "minsum" | "min" => Ok(CheckNodeRule::MinSum),
        "offset-minsum" => Ok(CheckNodeRule::OffsetMinSum),
        other => Err(PyValueError::new_err(format!(
            "unknown check-node rule {other:?}"
        ))),
    }
}

/// Decodes a batch into `x_hat` and `state_out`; `state_in` is 0 to start
/// from the channel.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (x_hat, state_out, llr, state_in, cn_of_edge, vn_of_edge, batch, num_cns,
                    num_vns, num_edges, cn_update, num_iter, llr_max, dtype, device_type,
                    device_index, stream))]
fn decode(
    py: Python<'_>,
    x_hat: usize,
    state_out: usize,
    llr: usize,
    state_in: usize,
    cn_of_edge: usize,
    vn_of_edge: usize,
    batch: usize,
    num_cns: usize,
    num_vns: usize,
    num_edges: usize,
    cn_update: &str,
    num_iter: usize,
    llr_max: Option<f64>,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    let shape = DecodeShape {
        batch,
        num_cns,
        num_vns,
        num_edges,
    };
    let options = Options {
        rule: rule(cn_update)?,
        num_iter,
        llr_max,
    };
    fn run<T: Real>(
        p: [usize; 6],
        shape: DecodeShape,
        options: Options,
        device: Device,
    ) -> Result<()> {
        // SAFETY: `sionna_rs._ops.phy.fec.ldpc` passes live, contiguous tensors
        // of these sizes, dtype and device (`state_in` may be 0, a null
        // pointer), and keeps them alive for the call.
        unsafe {
            ops::decode(
                p[0] as *mut T,
                p[1] as *mut T,
                p[2] as *const T,
                p[3] as *const T,
                p[4] as *const i64,
                p[5] as *const i64,
                shape,
                options,
                device,
            )
        }
    }
    let p = [x_hat, state_out, llr, state_in, cn_of_edge, vn_of_edge];
    let result = match dtype {
        "float32" => py.detach(|| run::<f32>(p, shape, options, device)),
        "float64" => py.detach(|| run::<f64>(p, shape, options, device)),
        other => return Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    };
    result.map_err(py_err)
}

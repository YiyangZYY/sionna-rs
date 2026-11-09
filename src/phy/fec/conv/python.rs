//! `_native.phy.fec.conv`: convolutional encoding, Viterbi and BCJR decoding
//! (`ops.rs`). Pointers are PyTorch's `data_ptr()`; layouts are in the header
//! of `ops.rs`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::ops::{self, Algorithm, ConvShape};
use crate::python::{device, py_err};
use crate::{Device, Real, Result};

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode, m)?)?;
    m.add_function(wrap_pyfunction!(decode_viterbi, m)?)?;
    m.add_function(wrap_pyfunction!(decode_bcjr, m)?)
}

/// Runs `run32` or `run64` for PyTorch's dtype name, without the GIL.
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

/// Encodes `[batch, num_syms - num_term]` bits into `cw`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (cw, bits, to_nodes, op_by_fromnode, batch, ns, conv_n, num_syms, num_term,
                    dtype, device_type, device_index, stream))]
fn encode(
    py: Python<'_>,
    cw: usize,
    bits: usize,
    to_nodes: usize,
    op_by_fromnode: usize,
    batch: usize,
    ns: usize,
    conv_n: usize,
    num_syms: usize,
    num_term: usize,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    let shape = ConvShape {
        batch,
        ns,
        conv_n,
        num_syms,
    };
    fn run<T: Real>(
        p: [usize; 4],
        shape: ConvShape,
        num_term: usize,
        device: Device,
    ) -> Result<()> {
        // SAFETY: `sionna_rs._ops.phy.fec.conv` passes live, contiguous tensors
        // of these sizes, dtype and device, and keeps them alive for the call.
        unsafe {
            ops::encode(
                p[0] as *mut T,
                p[1] as *const T,
                p[2] as *const i32,
                p[3] as *const i32,
                shape,
                num_term,
                device,
            )
        }
    }
    let p = [cw, bits, to_nodes, op_by_fromnode];
    by_dtype(
        py,
        dtype,
        || run::<f32>(p, shape, num_term, device),
        || run::<f64>(p, shape, num_term, device),
    )
}

/// Viterbi-decodes a batch into the `[batch, num_syms]` path inputs `u_hat`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (u_hat, y, to_nodes, op_by_fromnode, from_nodes, op_by_tonode, ip_by_tonode,
                    work_f, survivor, batch, ns, conv_n, num_syms, hard, terminate, dtype,
                    device_type, device_index, stream))]
fn decode_viterbi(
    py: Python<'_>,
    u_hat: usize,
    y: usize,
    to_nodes: usize,
    op_by_fromnode: usize,
    from_nodes: usize,
    op_by_tonode: usize,
    ip_by_tonode: usize,
    work_f: usize,
    survivor: usize,
    batch: usize,
    ns: usize,
    conv_n: usize,
    num_syms: usize,
    hard: bool,
    terminate: bool,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    let shape = ConvShape {
        batch,
        ns,
        conv_n,
        num_syms,
    };
    fn run<T: Real>(
        p: [usize; 9],
        shape: ConvShape,
        flags: [bool; 2],
        device: Device,
    ) -> Result<()> {
        // SAFETY: as for `encode`.
        unsafe {
            ops::decode_viterbi(
                p[0] as *mut T,
                p[1] as *const T,
                p[2] as *const i32,
                p[3] as *const i32,
                p[4] as *const i32,
                p[5] as *const i32,
                p[6] as *const i32,
                p[7] as *mut T,
                p[8] as *mut u8,
                shape,
                flags[0],
                flags[1],
                device,
            )
        }
    }
    let p = [
        u_hat,
        y,
        to_nodes,
        op_by_fromnode,
        from_nodes,
        op_by_tonode,
        ip_by_tonode,
        work_f,
        survivor,
    ];
    let flags = [hard, terminate];
    by_dtype(
        py,
        dtype,
        || run::<f32>(p, shape, flags, device),
        || run::<f64>(p, shape, flags, device),
    )
}

/// BCJR-decodes a batch into the `[batch, num_syms]` a posteriori logits `llr`;
/// `algorithm` is "map", "log" or "maxlog".
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (llr, y, llr_a, to_nodes, op_by_fromnode, from_nodes, op_by_tonode,
                    ip_by_tonode, alpha, work_f, batch, ns, conv_n, num_syms, algorithm,
                    terminate, dtype, device_type, device_index, stream))]
fn decode_bcjr(
    py: Python<'_>,
    llr: usize,
    y: usize,
    llr_a: usize,
    to_nodes: usize,
    op_by_fromnode: usize,
    from_nodes: usize,
    op_by_tonode: usize,
    ip_by_tonode: usize,
    alpha: usize,
    work_f: usize,
    batch: usize,
    ns: usize,
    conv_n: usize,
    num_syms: usize,
    algorithm: &str,
    terminate: bool,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    let shape = ConvShape {
        batch,
        ns,
        conv_n,
        num_syms,
    };
    let algorithm = match algorithm {
        "map" => Algorithm::Map,
        "log" => Algorithm::Log,
        "maxlog" => Algorithm::MaxLog,
        other => {
            return Err(PyValueError::new_err(format!(
                "algorithm must be map, log or maxlog, got {other}"
            )));
        }
    };
    fn run<T: Real>(
        p: [usize; 10],
        shape: ConvShape,
        algorithm: Algorithm,
        terminate: bool,
        device: Device,
    ) -> Result<()> {
        // SAFETY: as for `encode`.
        unsafe {
            ops::decode_bcjr(
                p[0] as *mut T,
                p[1] as *const T,
                p[2] as *const T,
                p[3] as *const i32,
                p[4] as *const i32,
                p[5] as *const i32,
                p[6] as *const i32,
                p[7] as *const i32,
                p[8] as *mut T,
                p[9] as *mut T,
                shape,
                algorithm,
                terminate,
                device,
            )
        }
    }
    let p = [
        llr,
        y,
        llr_a,
        to_nodes,
        op_by_fromnode,
        from_nodes,
        op_by_tonode,
        ip_by_tonode,
        alpha,
        work_f,
    ];
    by_dtype(
        py,
        dtype,
        || run::<f32>(p, shape, algorithm, terminate, device),
        || run::<f64>(p, shape, algorithm, terminate, device),
    )
}

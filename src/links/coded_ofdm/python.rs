//! Python bindings for `links/coded_ofdm`, as `_native.links.coded_ofdm`.

use crate::links::coded_ofdm::ops;
use crate::phy::mapping::Method;
use crate::python::{device, py_err};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn parse_method(name: &str) -> PyResult<Method> {
    match name {
        "app" => Ok(Method::App),
        "maxlog" => Ok(Method::MaxLog),
        other => Err(PyValueError::new_err(format!(
            "demapping method must be 'app' or 'maxlog', got {other:?}"
        ))),
    }
}

/// Runs fused `map -> h * x + Philox AWGN -> demap` into `llr`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn map_fading_awgn_demap(
    llr: u64,
    bits: u64,
    points: u64,
    h: u64,
    rng: u64,
    num_symbols: usize,
    num_bits: usize,
    no: f64,
    seed: u64,
    offset: u64,
    method: &str,
    dtype: &str,
    dev: &str,
    index: usize,
    stream: u64,
) -> PyResult<()> {
    let method = parse_method(method)?;
    let dev = device(dev, index, stream)?;
    match dtype {
        "float32" => unsafe {
            ops::map_fading_awgn_demap(
                llr as *mut f32,
                bits as *const u8,
                points as *const f32,
                h as *const f32,
                rng as *const u32,
                num_symbols,
                num_bits,
                no,
                seed,
                offset,
                method,
                dev,
            )
        },
        "float64" => unsafe {
            ops::map_fading_awgn_demap(
                llr as *mut f64,
                bits as *const u8,
                points as *const f64,
                h as *const f64,
                rng as *const u32,
                num_symbols,
                num_bits,
                no,
                seed,
                offset,
                method,
                dev,
            )
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "dtype must be 'float32' or 'float64', got {other:?}"
            )));
        }
    }
    .map_err(py_err)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(map_fading_awgn_demap, m)?)
}

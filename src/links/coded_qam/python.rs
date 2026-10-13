//! `_native.links.coded_qam`: fused map -> AWGN -> demap (`ops.rs`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::ops;
use crate::phy::mapping::Method;
use crate::python::{device, py_err};
use crate::{Device, Real, Result};

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(map_awgn_demap, m)?)
}

fn parse_method(name: &str) -> PyResult<Method> {
    match name {
        "app" => Ok(Method::App),
        "maxlog" => Ok(Method::MaxLog),
        other => Err(PyValueError::new_err(format!(
            "demapping_method must be 'app' or 'maxlog', got {other:?}"
        ))),
    }
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (llr, bits, points, rng, num_symbols, num_bits, no, seed, offset, method,
                    dtype, device_type, device_index, stream))]
fn map_awgn_demap(
    py: Python<'_>,
    llr: usize,
    bits: usize,
    points: usize,
    rng: usize,
    num_symbols: usize,
    num_bits: usize,
    no: f64,
    seed: u64,
    offset: u64,
    method: &str,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let dev = device(device_type, device_index, stream)?;
    let method = parse_method(method)?;
    fn run<T: Real>(
        p: [usize; 4],
        num_symbols: usize,
        num_bits: usize,
        no: f64,
        seed: u64,
        offset: u64,
        method: Method,
        dev: Device,
    ) -> Result<()> {
        // SAFETY: `sionna_rs._ops.links.coded_qam` passes live, contiguous buffers.
        unsafe {
            ops::map_awgn_demap(
                p[0] as *mut T,
                p[1] as *const u8,
                p[2] as *const T,
                p[3] as *const u32,
                num_symbols,
                num_bits,
                no,
                seed,
                offset,
                method,
                dev,
            )
        }
    }
    let p = [llr, bits, points, rng];
    let result = match dtype {
        "float32" => {
            py.detach(|| run::<f32>(p, num_symbols, num_bits, no, seed, offset, method, dev))
        }
        "float64" => {
            py.detach(|| run::<f64>(p, num_symbols, num_bits, no, seed, offset, method, dev))
        }
        other => return Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    };
    result.map_err(py_err)
}

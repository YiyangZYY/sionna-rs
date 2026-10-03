//! `_native.kernel_cache`: where cutile keeps compiled kernels, what it did,
//! and filling the cache the wheel ships (`crate::cuda::kernel_cache`).

use std::path::PathBuf;

use crate::cuda::kernel_cache;
use pyo3::prelude::*;

use super::py_err;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(use_dir, m)?)?;
    m.add_function(wrap_pyfunction!(stats, m)?)?;
    m.add_function(wrap_pyfunction!(fill, m)?)
}

/// Uses the kernel cache in `dir`, or none when `dir` is None.
#[pyfunction]
#[pyo3(signature = (dir))]
fn use_dir(dir: Option<PathBuf>) -> PyResult<()> {
    kernel_cache::use_dir(dir).map_err(py_err)
}

/// `(compiled, loaded, written, errors)`: kernels compiled by tileiras, read
/// from the cache, entries written, and cache I/O errors in this process.
#[pyfunction]
fn stats() -> (u64, u64, u64, u64) {
    let s = kernel_cache::stats();
    (s.compiled, s.loaded, s.written, s.errors)
}

/// Compiles every kernel for GPU `target` (e.g. "sm_90") into the cache in
/// use; returns their keys. Needs the CUDA toolkit, not a GPU.
#[pyfunction]
fn fill(py: Python<'_>, target: &str) -> PyResult<Vec<String>> {
    py.detach(|| kernel_cache::fill(target)).map_err(py_err)
}

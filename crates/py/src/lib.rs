//! The `sionna_rs._native` Python module. It only checks and converts: dtype,
//! shape, device and contiguity, then raw pointers and PyTorch's stream into
//! the views `sionna-ops` takes. It never computes.
//!
//! The public API is the Python package in `python/sionna_rs/`.

#[pyo3::pymodule]
mod _native {
    /// The version of the Rust engine, checked against the Python package's.
    #[pymodule_export]
    const VERSION: &str = env!("CARGO_PKG_VERSION");
}

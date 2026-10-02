//! The operations, device-independent like NumPy's ufuncs: each one picks the
//! device from its inputs, splits the batch to fit memory, and runs the
//! reference version (across the batch with rayon) or the CUDA kernel.
//!
//! The kernels are behind the `cuda` feature. This crate is also the future
//! public Rust API.

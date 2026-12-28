//! The `sionna_rs._native` Python module (feature `python`). It only checks
//! and converts: the raw facts of PyTorch's tensors (data pointers, sizes,
//! dtype, device and stream) into what each block's `ops.rs` takes, and their
//! errors into Python ones. It never computes.
//!
//! Tensors are checked (dtype, shape, contiguity, alignment) on the Python side,
//! in `sionna_rs/_ops/`, before their pointers reach this module. The public
//! API is the Python package in `python/sionna_rs/`.
//!
//! Submodules follow Sionna's module paths: `_native.phy.mapping`, ..., each
//! registered by the block's own `python.rs`.

use crate::{Device, Error};
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

#[cfg(feature = "cuda")]
mod kernel_cache;

/// An operation's error as the matching Python exception.
pub(crate) fn py_err(e: Error) -> PyErr {
    match e {
        Error::Invalid(m) => PyValueError::new_err(m),
        Error::Unsupported(m) => PyNotImplementedError::new_err(m),
        Error::Cuda(m) => PyRuntimeError::new_err(m),
    }
}

/// The device from what Python passes: `torch.device`'s type and index, and
/// the current stream's handle (ignored on CPU).
pub(crate) fn device(kind: &str, index: usize, stream: u64) -> PyResult<Device> {
    match kind {
        "cpu" => Ok(Device::Cpu),
        "cuda" => Ok(Device::Cuda { index, stream }),
        other => Err(PyValueError::new_err(format!(
            "tensors must be on the CPU or a CUDA GPU, got {other}"
        ))),
    }
}

/// Adds `name` as a submodule of `parent`, filled by `fill`.
fn submodule<'py>(
    parent: &Bound<'py, PyModule>,
    name: &str,
    fill: impl FnOnce(&Bound<'py, PyModule>) -> PyResult<()>,
) -> PyResult<()> {
    let m = PyModule::new(parent.py(), name)?;
    fill(&m)?;
    parent.add_submodule(&m)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Match maturin's PEP 440 spelling for Cargo release candidates.
    m.add("VERSION", env!("CARGO_PKG_VERSION").replace("-rc.", "rc"))?;
    // Whether this build carries the CUDA kernels, and their rows per block.
    m.add("HAS_CUDA", cfg!(feature = "cuda"))?;
    #[cfg(feature = "cuda")]
    m.add("CUDA_BLOCK", crate::cuda::BLOCK)?;
    #[cfg(feature = "cuda")]
    submodule(m, "kernel_cache", kernel_cache::register)?;
    submodule(m, "phy", |phy| {
        submodule(phy, "mapping", crate::phy::mapping::python::register)?;
        submodule(phy, "mimo", crate::phy::mimo::python::register)?;
        submodule(phy, "fec", |fec| {
            submodule(fec, "conv", crate::phy::fec::conv::python::register)?;
            submodule(fec, "ldpc", crate::phy::fec::ldpc::python::register)?;
            submodule(fec, "linear", crate::phy::fec::linear::python::register)?;
            submodule(fec, "polar", crate::phy::fec::polar::python::register)
        })
    })?;
    submodule(m, "links", |links| {
        submodule(
            links,
            "coded_qam",
            crate::links::coded_qam::python::register,
        )?;
        submodule(
            links,
            "coded_ofdm",
            crate::links::coded_ofdm::python::register,
        )
    })?;
    submodule(m, "sys", |sys| {
        submodule(
            sys,
            "effective_sinr",
            crate::sys::effective_sinr::python::register,
        )?;
        submodule(
            sys,
            "link_adaptation",
            crate::sys::link_adaptation::python::register,
        )?;
        submodule(sys, "metrics", crate::sys::metrics::python::register)?;
        submodule(
            sys,
            "phy_abstraction",
            crate::sys::phy_abstraction::python::register,
        )?;
        submodule(
            sys,
            "power_control",
            crate::sys::power_control::python::register,
        )?;
        submodule(sys, "scheduling", crate::sys::scheduling::python::register)?;
        submodule(sys, "sim", crate::sys::sim::python::register)?;
        submodule(sys, "topology", crate::sys::topology::python::register)
    })?;
    submodule(m, "rt", |rt| {
        submodule(rt, "bvh", crate::rt::bvh::python::register)?;
        submodule(
            rt,
            "path_solvers",
            crate::rt::path_solvers::python::register,
        )?;
        submodule(
            rt,
            "radio_map_solvers",
            crate::rt::radio_map_solvers::python::register,
        )
    })
}

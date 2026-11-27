//! Effective SINR mapping: Sionna's `sionna/sys/effective_sinr.py`.
//!
//! - `eesm.rs`: the reference version (the maths);
//! - `ops.rs`: the operation on raw buffers, on CPU or GPU;
//! - `cuda/`: the fused GPU kernel;
//! - `python.rs`: `_native.sys.effective_sinr`.

mod eesm;
pub mod ops;

#[cfg(feature = "cuda")]
pub(crate) mod cuda;
#[cfg(feature = "python")]
pub(crate) mod python;

pub use eesm::eesm_sample;

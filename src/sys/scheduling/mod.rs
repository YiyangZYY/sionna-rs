//! Proportional-fair scheduling: Sionna's `sionna/sys/scheduling.py`.
//!
//! - `pf.rs`: the reference version (the maths);
//! - `ops.rs`: the operation on raw buffers, on CPU or GPU;
//! - `cuda/`: the fused GPU kernel;
//! - `python.rs`: `_native.sys.scheduling`.

pub mod ops;
mod pf;

#[cfg(feature = "cuda")]
pub(crate) mod cuda;
#[cfg(feature = "python")]
pub(crate) mod python;

pub use pf::{EPS, pf_schedule_sumimo_sample};

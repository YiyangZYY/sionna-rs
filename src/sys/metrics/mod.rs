//! System-level interference-geometry metrics.
//!
//! Follows `sionna/sys/metrics.py` in Sionna 2.2.1.

#[allow(clippy::module_inception)]
mod metrics;
pub mod ops;

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "python")]
pub mod python;

pub use metrics::{DB_TO_NEPER, NEPER_TO_DB, geometry_sinr_sample};

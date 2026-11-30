//! Hexagonal-grid topology wraparound distance calculation.
//!
//! Follows `sionna/sys/topology.py` in Sionna 2.2.1.

pub mod ops;
mod wraparound;

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "python")]
pub mod python;

pub use wraparound::{NUM_MIRRORS, hex_wraparound_dist_sample, hex_wraparound_dist_ut};

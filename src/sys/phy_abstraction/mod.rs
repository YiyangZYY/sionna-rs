//! Physical-layer abstraction: BLER table lookup and TB BLER.
//!
//! Follows `sionna/sys/phy_abstraction.py` in Sionna 2.2.1.

mod bler;
pub mod ops;

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "python")]
pub mod python;

pub use bler::{BlerGrid, BlerTableShape, grid_index, harq_feedback, phy_get_bler_sample, tb_bler};

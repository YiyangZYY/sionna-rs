//! Linear block codes: Sionna's `sionna/phy/fec/linear/`.
//!
//! - `osd.rs`: the reference version of ordered-statistics decoding;
//! - `ops.rs`: the operation on raw buffers, across the batch;
//! - `python.rs`: `_native.phy.fec.linear`.
//!
//! The encoder is a matrix product in PyTorch (`python/sionna_rs/phy/fec/linear/`).

pub mod ops;
pub mod osd;

#[cfg(feature = "python")]
pub(crate) mod python;

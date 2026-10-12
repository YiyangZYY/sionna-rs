//! Polar decoding: Sionna's `sionna/phy/fec/polar/`.
//!
//! - `boxplus.rs`, `sc.rs`, `scl.rs`, `bp.rs`: the reference versions of
//!   successive-cancellation, Fast-SCL list and belief-propagation decoding
//!   (the maths);
//! - `ops.rs`: the operations on raw buffers, across the batch;
//! - `python.rs`: `_native.phy.fec.polar`.
//!
//! The encoders, the code construction, the CRC, rate recovery and the choice
//! of an SCL candidate by its CRC are in PyTorch (`python/sionna_rs/phy/fec/`).

mod boxplus;
pub mod bp;
pub mod ops;
pub mod sc;
pub mod scl;

#[cfg(feature = "cuda")]
pub(crate) mod cuda;

#[cfg(feature = "python")]
pub(crate) mod python;

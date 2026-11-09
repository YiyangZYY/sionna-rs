//! Convolutional codes: Sionna's `sionna/phy/fec/conv/`.
//!
//! - `trellis.rs`, `viterbi.rs`, `bcjr.rs`: the reference versions of the
//!   trellis and encoding, Viterbi decoding and BCJR decoding (the maths);
//! - `ops.rs`: the operations on raw buffers, across the batch;
//! - `python.rs`: `_native.phy.fec.conv`.
//!
//! The trellis tables and the choice of polynomials are built in PyTorch
//! (`python/sionna_rs/phy/fec/conv/`).

pub mod bcjr;
pub mod ops;
pub mod trellis;
pub mod viterbi;

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "python")]
pub(crate) mod python;

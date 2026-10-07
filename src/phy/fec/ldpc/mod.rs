//! LDPC decoding: Sionna's `sionna/phy/fec/ldpc/`.
//!
//! - `check_node.rs`, `decode.rs`: the reference version of flooding belief
//!   propagation (the maths);
//! - `ops.rs`: the operation on raw buffers, across the batch;
//! - `python.rs`: `_native.phy.fec.ldpc`.
//!
//! The encoder, the code construction and the other decoder options are in
//! PyTorch (`python/sionna_rs/phy/fec/ldpc/`).

mod check_node;
mod decode;
pub mod ops;

#[cfg(feature = "cuda")]
pub(crate) mod cuda;

#[cfg(feature = "python")]
pub(crate) mod python;

pub use check_node::CheckNodeRule;
pub use decode::{Graph, Options, decode};

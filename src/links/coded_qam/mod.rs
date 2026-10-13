//! Coded QAM over AWGN (kind c): fused map -> AWGN -> demap.
//!
//! - `channel.rs`: CPU reference (exact QAM mapping, Philox-4x32-10 AWGN, and
//!   APP / max-log demapping);
//! - `ops.rs`: raw-buffer dispatch across CPU (rayon) and CUDA;
//! - `cuda/`: single-launch `cutile-rs` kernel (`map_awgn_demap`);
//! - `python.rs`: `_native.links.coded_qam`.

pub mod channel;
pub mod ops;

#[cfg(feature = "cuda")]
pub(crate) mod cuda;

#[cfg(feature = "python")]
pub(crate) mod python;

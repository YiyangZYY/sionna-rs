//! Coded QAM over AWGN or Rayleigh fading (kind c): fused map -> channel -> demap.
//!
//! - `channel.rs`: CPU reference (exact QAM mapping, Philox-4x32-10 AWGN and fading, and
//!   APP / max-log demapping);
//! - `ops.rs`: raw-buffer dispatch across CPU (rayon) and CUDA;
//! - `cuda/`: single-launch `cutile-rs` kernel (`map_channel_demap`);
//! - `python.rs`: `_native.links.coded_qam`.

pub mod channel;
pub mod ops;

#[cfg(feature = "cuda")]
pub(crate) mod cuda;

#[cfg(feature = "python")]
pub(crate) mod python;

//! The sionna-rs engine: NVIDIA Sionna's blocks in Rust, with CUDA kernels.
//!
//! The modules follow Sionna's module tree (`phy::mapping`, `phy::fec::ldpc`,
//! ...). Each block's folder holds, side by side:
//! - the reference version: the maths written to be read next to the paper or
//!   the 3GPP spec. What is correct is defined there, and it runs on CPU;
//! - `ops.rs`: the operations on raw buffers, which pick the device and run
//!   the reference version across the batch (rayon) or the CUDA kernels;
//! - `cuda/`: the fused kernels (feature `cuda`), tested against the
//!   reference version;
//! - `python.rs`: its part of the `sionna_rs._native` module (feature
//!   `python`), which only checks and converts.
//!
//! The public API is the Python package in `python/sionna_rs/`.

mod device;
mod error;
pub mod philox;
mod real;

pub mod links;
pub mod phy;
pub mod rt;
pub mod sys;

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "python")]
mod python;

pub use device::Device;
pub use error::{Error, Result};
pub use real::Real;

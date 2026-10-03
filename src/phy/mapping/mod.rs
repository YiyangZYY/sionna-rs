//! Constellations, mapping and demapping: Sionna's `sionna/phy/mapping.py`.
//!
//! - `demap.rs`, `demap_grad.rs`: the reference versions (the maths);
//! - `ops.rs`: the operations on raw buffers, on CPU or GPU;
//! - `cuda/`: the fused kernels;
//! - `python.rs`: `_native.phy.mapping`.

mod demap;
mod demap_grad;
pub mod ops;

#[cfg(feature = "cuda")]
pub(crate) mod cuda;
#[cfg(feature = "python")]
pub(crate) mod python;

pub use demap::{Method, demap, demap_symbol, label_bit};
pub use demap_grad::{demap_grad, demap_grad_symbol};

//! What every CUDA kernel shares (feature `cuda`): borrowing PyTorch's context,
//! streams and memory, and the kernel cache the wheel ships.
//!
//! The kernels themselves, written with NVIDIA cuda-rust (cutile-rs for dense
//! maths, cuda-oxide for irregular work), sit in each block's `cuda/` folder
//! next to the reference version they are tested against. Only a block's
//! `ops.rs` launches them.

pub(crate) mod borrow;
pub mod kernel_cache;

/// Rows (symbols, codewords, ...) per kernel block. The callers pad their row
/// count to a multiple of it; one value for every kernel keeps that simple.
pub const BLOCK: usize = 64;

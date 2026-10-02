//! Fused CUDA kernels, written with NVIDIA cuda-rust: cutile-rs for dense
//! maths, cuda-oxide for irregular work.
//!
//! Each kernel sits at the same path and file name as its reference version in
//! `sionna-ref` and is tested against it. All cuda-rust code stays in this
//! crate, so its API breakage stays here too. Only `sionna-ops` calls it.

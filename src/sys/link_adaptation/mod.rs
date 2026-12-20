//! Inner-loop and outer-loop link adaptation: Sionna's `sionna/sys/link_adaptation.py`.
//!
//! - `la.rs`: CPU reference implementations (`illa_sample`, `illa_select_from_tbler`,
//!   `olla_update_sample`);
//! - `ops.rs`: batched operations on raw buffers, on CPU or GPU;
//! - `cuda/`: fused cutile-rs CUDA kernels;
//! - `python.rs`: `_native.sys.link_adaptation`.

mod la;
pub mod ops;

#[cfg(feature = "cuda")]
pub(crate) mod cuda;
#[cfg(feature = "python")]
pub(crate) mod python;

pub use la::{BlerTableGrid, illa_sample, illa_select_from_tbler, olla_update_sample};
pub(crate) use la::{decode_mcs_nr, tb_cb_nr};

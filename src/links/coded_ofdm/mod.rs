//! Fused coded-OFDM data-RE channel (`map -> h * x + Philox AWGN -> coherent demap`).
//!
//! Takes precomputed per-symbol complex channel gains `h` (e.g. from `TDL` +
//! `cir_to_ofdm_channel` on the data resource elements) and fuses QAM mapping,
//! fading + Philox-4x32-10 AWGN, and coherent soft demapping into one pass
//! without materializing intermediate symbols, noise, or equalized grids.

pub mod channel;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod ops;
#[cfg(feature = "python")]
pub mod python;

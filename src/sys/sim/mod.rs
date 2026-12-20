//! Macro-fused multi-slot system-level simulation engine.
//!
//! Runs `num_slots` consecutive slots of:
//! `PFSchedulerSUMIMO -> downlink_fair_power_control -> OLLA/ILLA -> PHYAbstraction -> HARQ`
//! entirely inside Rust (parallelized over `batch_size` with `rayon`), eliminating
//! per-slot Python/PyTorch round-trips.

pub mod ops;
#[cfg(feature = "python")]
pub mod python;
pub mod slots;

pub use slots::{SlotSimConfig, SlotSimOutput, simulate_slots_batch};

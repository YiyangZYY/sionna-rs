//! Transmit power control: Sionna's `sionna/sys/power_control.py`.
//!
//! - `uplink.rs`: open-loop uplink power control (3GPP TS 38.213 Sec. 7.1.1);
//! - `downlink.rs`: alpha-fair downlink power control via fused KKT nested bisection;
//! - `ops.rs`: batched operations on raw buffers, on CPU or GPU;
//! - `cuda/`: fused cutile-rs CUDA kernels;
//! - `python.rs`: `_native.sys.power_control`.

mod downlink;
pub mod ops;
mod uplink;

#[cfg(feature = "cuda")]
pub(crate) mod cuda;
#[cfg(feature = "python")]
pub(crate) mod python;

pub use downlink::{
    FairPowerConfig, downlink_fair_power_control, downlink_fair_power_control_sample,
};
pub use uplink::{open_loop_uplink_power_control, open_loop_uplink_power_control_ut};

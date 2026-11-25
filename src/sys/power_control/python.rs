//! `_native.sys.power_control`: uplink and downlink power control (`ops.rs`).
//! Pointers are PyTorch's `data_ptr()`; layouts are in the header of `ops.rs`.

use super::downlink::FairPowerConfig;
use super::ops;
use crate::python::{device, py_err};
use crate::{Device, Real, Result};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ul_open_loop_pc, m)?)?;
    m.add_function(wrap_pyfunction!(dl_fair_pc, m)?)
}

/// Open-loop uplink transmit power control into `out_tx_power`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn ul_open_loop_pc(
    py: Python<'_>,
    out_tx_power: usize,
    pathloss: usize,
    num_rb: usize,
    alpha: usize,
    p0_dbm: usize,
    ut_max_power_dbm: usize,
    n: usize,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    fn run<T: Real>(p: [usize; 6], n: usize, device: Device) -> Result<()> {
        // SAFETY: `sionna_rs._ops.sys.power_control` passes live, contiguous tensors.
        unsafe {
            ops::ul_open_loop_pc(
                p[0] as *mut T,
                p[1] as *const T,
                p[2] as *const T,
                p[3] as *const T,
                p[4] as *const T,
                p[5] as *const T,
                n,
                device,
            )
        }
    }
    let p = [
        out_tx_power,
        pathloss,
        num_rb,
        alpha,
        p0_dbm,
        ut_max_power_dbm,
    ];
    let result = match dtype {
        "float32" => py.detach(|| run::<f32>(p, n, device)),
        "float64" => py.detach(|| run::<f64>(p, n, device)),
        other => return Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    };
    result.map_err(py_err)
}

/// Alpha-fair downlink transmit power control into `(out_tx_power, out_utility, out_mu_inv)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn dl_fair_pc(
    py: Python<'_>,
    out_tx_power: usize,
    out_utility: usize,
    out_mu_inv: usize,
    pathloss: usize,
    i_plus_n: usize,
    num_re: usize,
    bs_max_power_dbm: usize,
    guar_ratio: usize,
    batch: usize,
    num_ut: usize,
    fairness: f64,
    eps_x: f64,
    eps_y: f64,
    max_n_iter: usize,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    let device = device(device_type, device_index, stream)?;
    let cfg = FairPowerConfig {
        eps_x,
        eps_y,
        max_n_iter,
    };
    fn run<T: Real>(
        p: [usize; 8],
        batch: usize,
        num_ut: usize,
        fairness: f64,
        cfg: FairPowerConfig,
        device: Device,
    ) -> Result<()> {
        // SAFETY: `sionna_rs._ops.sys.power_control` passes live, contiguous tensors.
        unsafe {
            ops::dl_fair_pc(
                p[0] as *mut T,
                p[1] as *mut T,
                p[2] as *mut T,
                p[3] as *const T,
                p[4] as *const T,
                p[5] as *const T,
                p[6] as *const T,
                p[7] as *const T,
                batch,
                num_ut,
                fairness,
                cfg,
                device,
            )
        }
    }
    let p = [
        out_tx_power,
        out_utility,
        out_mu_inv,
        pathloss,
        i_plus_n,
        num_re,
        bs_max_power_dbm,
        guar_ratio,
    ];
    let result = match dtype {
        "float32" => py.detach(|| run::<f32>(p, batch, num_ut, fairness, cfg, device)),
        "float64" => py.detach(|| run::<f64>(p, batch, num_ut, fairness, cfg, device)),
        other => return Err(PyValueError::new_err(format!("unsupported dtype {other}"))),
    };
    result.map_err(py_err)
}

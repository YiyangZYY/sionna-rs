//! `_native.rt.radio_map_solvers`: PyO3 boundary for batched planar radio-map tracing.

use super::ops;
use crate::python::{device, py_err};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(trace_radio_map_planar, m)?)?;
    m.add_function(wrap_pyfunction!(project_planar_cells, m)?)?;
    m.add_function(wrap_pyfunction!(lambertian_field, m)?)
}

/// Fused multi-TX multi-bounce planar radio-map ray tracing into `out_cells` and `out_contribs`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn trace_radio_map_planar(
    py: Python<'_>,
    out_cells: usize,
    out_contribs: usize,
    tx_positions: usize,
    ray_power: usize,
    obj_refl: usize,
    node_bounds: usize,
    node_meta: usize,
    tri_v0: usize,
    tri_e1: usize,
    tri_e2: usize,
    tri_ids: usize,
    plane_params: usize,
    num_tx: usize,
    num_rays_padded: usize,
    num_rays_logical: usize,
    num_nodes: usize,
    num_tris: usize,
    nx: i32,
    ny: i32,
    max_depth: i32,
    max_obj_id: i32,
    iso_power: i32,
    coeff: f32,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    if dtype != "float32" {
        return Err(PyValueError::new_err(format!(
            "radio_map trace_radio_map_planar requires float32, got {dtype}"
        )));
    }
    let dev = device(device_type, device_index, stream)?;
    py.detach(|| unsafe {
        ops::trace_radio_map_planar(
            out_cells as *mut i32,
            out_contribs as *mut f32,
            tx_positions as *const f32,
            ray_power as *const f32,
            obj_refl as *const f32,
            node_bounds as *const f32,
            node_meta as *const i32,
            tri_v0 as *const f32,
            tri_e1 as *const f32,
            tri_e2 as *const f32,
            tri_ids as *const i32,
            plane_params as *const f32,
            num_tx,
            num_rays_padded,
            num_rays_logical,
            num_nodes,
            num_tris,
            nx,
            ny,
            max_depth,
            max_obj_id,
            iso_power,
            coeff,
            dev,
        )
    })
    .map_err(py_err)
}

/// Project ray segments into flat per-site cell indices and power contributions.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn project_planar_cells(
    py: Python<'_>,
    indices: usize,
    contributions: usize,
    origins: usize,
    dirs: usize,
    next_hit: usize,
    power: usize,
    sites: usize,
    center: usize,
    rotation: usize,
    cell_size: usize,
    rays: usize,
    num_tx: i32,
    nx: i32,
    ny: i32,
    coefficient: f32,
    polarized: bool,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    if dtype != "float32" {
        return Err(PyValueError::new_err(
            "project_planar_cells requires float32",
        ));
    }
    let dev = device(device_type, device_index, stream)?;
    py.detach(|| unsafe {
        ops::project_planar_cells(
            indices as *mut i64,
            contributions as *mut f32,
            origins as *const f32,
            dirs as *const f32,
            next_hit as *const f32,
            power as *const f32,
            sites as *const i64,
            center as *const f32,
            rotation as *const f32,
            cell_size as *const f32,
            rays,
            num_tx,
            nx,
            ny,
            coefficient,
            polarized,
            dev,
        )
    })
    .map_err(py_err)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn lambertian_field(
    py: Python<'_>,
    output: usize,
    inputs: [usize; 7],
    n: usize,
    ports: usize,
    angle: f32,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    if dtype != "float32" {
        return Err(PyValueError::new_err("lambertian_field requires float32"));
    }
    let dev = device(device_type, device_index, stream)?;
    py.detach(|| unsafe {
        ops::lambertian_field(
            output as *mut f32,
            inputs.map(|p| p as *const f32),
            n,
            ports,
            angle,
            dev,
        )
    })
    .map_err(py_err)
}

//! `_native.rt.bvh`: BVH builder and ray-tracing ops (`bvh.rs` / `ops.rs`).
//! Pointers are PyTorch's `data_ptr()`; layouts are in the header of `ops.rs`.

use super::{Bvh, ops};
use crate::python::{device, py_err};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type BuiltBvhBuffers = (Vec<f32>, Vec<i32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<i32>);

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_bvh, m)?)?;
    m.add_function(wrap_pyfunction!(trace_closest, m)?)?;
    m.add_function(wrap_pyfunction!(trace_occluded, m)?)?;
    m.add_function(wrap_pyfunction!(trace_radio_map_planar, m)?)?;
    m.add_function(wrap_pyfunction!(trace_sb_chains, m)?)
}

/// Builds a flattened SAH-binned pre-order BVH on CPU from contiguous tensors:
/// `vertices [num_verts, 3]` (`f32`), `faces [num_faces, 3]` (`i32`), `obj_ids [num_faces]` (`i32`).
///
/// Returns `(node_bounds, node_meta, tri_v0, tri_e1, tri_e2, tri_ids)` as flat vectors.
#[pyfunction]
fn build_bvh(
    py: Python<'_>,
    vertices_ptr: usize,
    num_verts: usize,
    faces_ptr: usize,
    num_faces: usize,
    obj_ids_ptr: usize,
) -> PyResult<BuiltBvhBuffers> {
    if num_faces == 0 {
        return Ok((
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ));
    }
    let (verts_raw, faces_raw, obj_ids_raw) = unsafe {
        (
            std::slice::from_raw_parts(vertices_ptr as *const f32, num_verts * 3),
            std::slice::from_raw_parts(faces_ptr as *const i32, num_faces * 3),
            std::slice::from_raw_parts(obj_ids_ptr as *const i32, num_faces),
        )
    };

    let mut faces = Vec::with_capacity(num_faces);
    for (f_idx, f) in faces_raw.as_chunks::<3>().0.iter().enumerate() {
        let mut tri = [0u32; 3];
        for (k, &vi) in f.iter().enumerate() {
            if vi < 0 || (vi as usize) >= num_verts {
                return Err(PyValueError::new_err(format!(
                    "face {f_idx} vertex index {vi} out of bounds for {num_verts} vertices"
                )));
            }
            tri[k] = vi as u32;
        }
        faces.push(tri);
    }

    let verts: Vec<[f32; 3]> = verts_raw.as_chunks::<3>().0.to_vec();
    let obj_ids = obj_ids_raw.to_vec();

    let bvh = py.detach(|| Bvh::build(&verts, &faces, &obj_ids));
    Ok((
        bvh.node_bounds,
        bvh.node_meta,
        bvh.tri_v0,
        bvh.tri_e1,
        bvh.tri_e2,
        bvh.tri_ids,
    ))
}

/// Traces `num_rays` closest-hit rays into `out_t`, `out_uv`, `out_ids`, `out_normal`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn trace_closest(
    py: Python<'_>,
    out_t: usize,
    out_uv: usize,
    out_ids: usize,
    out_normal: usize,
    ray_orig: usize,
    ray_dir: usize,
    node_bounds: usize,
    node_meta: usize,
    tri_v0: usize,
    tri_e1: usize,
    tri_e2: usize,
    tri_ids: usize,
    num_rays: usize,
    num_nodes: usize,
    num_tris: usize,
    t_min: f32,
    t_max: f32,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    if dtype != "float32" {
        return Err(PyValueError::new_err(format!(
            "bvh trace_closest requires float32, got {dtype}"
        )));
    }
    let dev = device(device_type, device_index, stream)?;
    py.detach(|| unsafe {
        ops::trace_closest(
            out_t as *mut f32,
            out_uv as *mut f32,
            out_ids as *mut i32,
            out_normal as *mut f32,
            ray_orig as *const f32,
            ray_dir as *const f32,
            node_bounds as *const f32,
            node_meta as *const i32,
            tri_v0 as *const f32,
            tri_e1 as *const f32,
            tri_e2 as *const f32,
            tri_ids as *const i32,
            num_rays,
            num_nodes,
            num_tris,
            t_min,
            t_max,
            dev,
        )
    })
    .map_err(py_err)
}

/// Traces `num_rays` occlusion (any-hit) rays into `out_occ` (`u8` / `torch.bool`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn trace_occluded(
    py: Python<'_>,
    out_occ: usize,
    ray_orig: usize,
    ray_dir: usize,
    node_bounds: usize,
    node_meta: usize,
    tri_v0: usize,
    tri_e1: usize,
    tri_e2: usize,
    num_rays: usize,
    num_nodes: usize,
    num_tris: usize,
    t_min: f32,
    t_max: f32,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    if dtype != "float32" {
        return Err(PyValueError::new_err(format!(
            "bvh trace_occluded requires float32, got {dtype}"
        )));
    }
    let dev = device(device_type, device_index, stream)?;
    py.detach(|| unsafe {
        ops::trace_occluded(
            out_occ as *mut u8,
            ray_orig as *const f32,
            ray_dir as *const f32,
            node_bounds as *const f32,
            node_meta as *const i32,
            tri_v0 as *const f32,
            tri_e1 as *const f32,
            tri_e2 as *const f32,
            num_rays,
            num_nodes,
            num_tris,
            t_min,
            t_max,
            dev,
        )
    })
    .map_err(py_err)
}

/// Fused multi-bounce planar radio-map ray tracing into `out_cells` and `out_contribs`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn trace_radio_map_planar(
    py: Python<'_>,
    out_cells: usize,
    out_contribs: usize,
    ray_power: usize,
    obj_refl: usize,
    node_bounds: usize,
    node_meta: usize,
    tri_v0: usize,
    tri_e1: usize,
    tri_e2: usize,
    tri_ids: usize,
    plane_params: usize,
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
            "bvh trace_radio_map_planar requires float32, got {dtype}"
        )));
    }
    let dev = device(device_type, device_index, stream)?;
    py.detach(|| unsafe {
        ops::trace_radio_map_planar(
            out_cells as *mut i32,
            out_contribs as *mut f32,
            ray_power as *const f32,
            obj_refl as *const f32,
            node_bounds as *const f32,
            node_meta as *const i32,
            tri_v0 as *const f32,
            tri_e1 as *const f32,
            tri_e2 as *const f32,
            tri_ids as *const i32,
            plane_params as *const f32,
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

/// Fused Shoot-and-Bounce specular candidate chain tracing into `out_tris`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn trace_sb_chains(
    py: Python<'_>,
    out_tris: usize,
    node_bounds: usize,
    node_meta: usize,
    tri_v0: usize,
    tri_e1: usize,
    tri_e2: usize,
    num_rays_padded: usize,
    num_rays_logical: usize,
    num_nodes: usize,
    num_tris: usize,
    tx_x: f32,
    tx_y: f32,
    tx_z: f32,
    max_depth: i32,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    if dtype != "float32" {
        return Err(PyValueError::new_err(format!(
            "bvh trace_sb_chains requires float32, got {dtype}"
        )));
    }
    let dev = device(device_type, device_index, stream)?;
    py.detach(|| unsafe {
        ops::trace_sb_chains(
            out_tris as *mut i32,
            node_bounds as *const f32,
            node_meta as *const i32,
            tri_v0 as *const f32,
            tri_e1 as *const f32,
            tri_e2 as *const f32,
            num_rays_padded,
            num_rays_logical,
            num_nodes,
            num_tris,
            tx_x,
            tx_y,
            tx_z,
            max_depth,
            dev,
        )
    })
    .map_err(py_err)
}

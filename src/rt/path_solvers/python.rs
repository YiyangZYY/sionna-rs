//! `_native.rt.path_solvers`: PyO3 boundary for Shoot-and-Bounce + Image Method.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::ops;
use super::sb::TraceConfig;
use crate::python::{device, py_err};
use crate::rt::bvh::BvhView;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(trace_paths, m)?)?;
    m.add_function(wrap_pyfunction!(refine_gpu_sb, m)?)?;
    m.add_function(wrap_pyfunction!(trace_sb_chains, m)?)
}

type TracePathsResult = (Vec<f32>, Vec<f32>, Vec<i32>, Vec<i32>, Vec<u8>, usize);

/// Traces validated LoS + specular/refraction/diffuse paths on CPU BVH buffers.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn trace_paths(
    py: Python<'_>,
    node_bounds_ptr: usize,
    node_meta_ptr: usize,
    tri_v0_ptr: usize,
    tri_e1_ptr: usize,
    tri_e2_ptr: usize,
    tri_ids_ptr: usize,
    num_nodes: usize,
    num_tris: usize,
    tx_ptr: usize,
    num_tx: usize,
    rx_ptr: usize,
    num_rx: usize,
    max_depth: usize,
    num_samples: usize,
    max_paths_per_pair: usize,
    los: bool,
    specular_reflection: bool,
    diffuse_reflection: bool,
    refraction: bool,
) -> PyResult<TracePathsResult> {
    if num_tx == 0 || num_rx == 0 {
        return Err(PyValueError::new_err(
            "num_tx and num_rx must both be positive",
        ));
    }

    // SAFETY: `sionna_rs._ops.rt.path_solvers` passes live contiguous CPU tensors.
    let (node_bounds, node_meta, tri_v0, tri_e1, tri_e2, tri_ids, tx_raw, rx_raw) = unsafe {
        (
            if num_nodes == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(node_bounds_ptr as *const f32, num_nodes * 6)
            },
            if num_nodes == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(node_meta_ptr as *const i32, num_nodes * 3)
            },
            if num_tris == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(tri_v0_ptr as *const f32, num_tris * 3)
            },
            if num_tris == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(tri_e1_ptr as *const f32, num_tris * 3)
            },
            if num_tris == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(tri_e2_ptr as *const f32, num_tris * 3)
            },
            if num_tris == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(tri_ids_ptr as *const i32, num_tris * 2)
            },
            std::slice::from_raw_parts(tx_ptr as *const f32, num_tx * 3),
            std::slice::from_raw_parts(rx_ptr as *const f32, num_rx * 3),
        )
    };

    let bvh = BvhView {
        num_nodes,
        num_tris,
        node_bounds,
        node_meta,
        tri_v0,
        tri_e1,
        tri_e2,
        tri_ids,
    };
    let tx_pos: Vec<[f32; 3]> = tx_raw.as_chunks::<3>().0.to_vec();
    let rx_pos: Vec<[f32; 3]> = rx_raw.as_chunks::<3>().0.to_vec();
    let cfg = TraceConfig {
        max_depth,
        num_samples,
        max_paths_per_pair,
        los,
        specular_reflection,
        diffuse_reflection,
        refraction,
    };

    let out = py
        .detach(|| ops::trace_paths(bvh, &tx_pos, &rx_pos, cfg))
        .map_err(py_err)?;
    Ok((
        out.vertices,
        out.normals,
        out.objects,
        out.interactions,
        out.valid,
        out.max_paths,
    ))
}

/// Refines GPU-traced Shoot-and-Bounce triangle chains via exact Image Method on CPU.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn refine_gpu_sb(
    py: Python<'_>,
    node_bounds_ptr: usize,
    node_meta_ptr: usize,
    tri_v0_ptr: usize,
    tri_e1_ptr: usize,
    tri_e2_ptr: usize,
    tri_ids_ptr: usize,
    num_nodes: usize,
    num_tris: usize,
    tx_ptr: usize,
    num_tx: usize,
    rx_ptr: usize,
    num_rx: usize,
    gpu_tris_ptr: usize,
    num_rays: usize,
    max_depth: usize,
    max_paths_per_pair: usize,
    los: bool,
) -> PyResult<TracePathsResult> {
    if num_tx == 0 || num_rx == 0 {
        return Err(PyValueError::new_err(
            "num_tx and num_rx must both be positive",
        ));
    }
    let (node_bounds, node_meta, tri_v0, tri_e1, tri_e2, tri_ids, tx_raw, rx_raw, gpu_tris) = unsafe {
        (
            if num_nodes == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(node_bounds_ptr as *const f32, num_nodes * 6)
            },
            if num_nodes == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(node_meta_ptr as *const i32, num_nodes * 3)
            },
            if num_tris == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(tri_v0_ptr as *const f32, num_tris * 3)
            },
            if num_tris == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(tri_e1_ptr as *const f32, num_tris * 3)
            },
            if num_tris == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(tri_e2_ptr as *const f32, num_tris * 3)
            },
            if num_tris == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(tri_ids_ptr as *const i32, num_tris * 2)
            },
            std::slice::from_raw_parts(tx_ptr as *const f32, num_tx * 3),
            std::slice::from_raw_parts(rx_ptr as *const f32, num_rx * 3),
            std::slice::from_raw_parts(gpu_tris_ptr as *const i32, num_tx * num_rays * max_depth),
        )
    };
    let bvh = BvhView {
        num_nodes,
        num_tris,
        node_bounds,
        node_meta,
        tri_v0,
        tri_e1,
        tri_e2,
        tri_ids,
    };
    let tx_pos: Vec<[f32; 3]> = tx_raw.as_chunks::<3>().0.to_vec();
    let rx_pos: Vec<[f32; 3]> = rx_raw.as_chunks::<3>().0.to_vec();
    let cfg = TraceConfig {
        max_depth,
        num_samples: num_rays,
        max_paths_per_pair,
        los,
        specular_reflection: true,
        diffuse_reflection: false,
        refraction: false,
    };
    let out = py
        .detach(|| ops::refine_gpu_sb(bvh, &tx_pos, &rx_pos, gpu_tris, num_rays, cfg))
        .map_err(py_err)?;
    Ok((
        out.vertices,
        out.normals,
        out.objects,
        out.interactions,
        out.valid,
        out.max_paths,
    ))
}

/// Fused multi-TX Shoot-and-Bounce specular candidate chain tracing into `out_tris`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn trace_sb_chains(
    py: Python<'_>,
    out_tris: usize,
    tx_positions: usize,
    node_bounds: usize,
    node_meta: usize,
    tri_v0: usize,
    tri_e1: usize,
    tri_e2: usize,
    num_tx: usize,
    num_rays_padded: usize,
    num_rays_logical: usize,
    num_nodes: usize,
    num_tris: usize,
    max_depth: i32,
    dtype: &str,
    device_type: &str,
    device_index: usize,
    stream: u64,
) -> PyResult<()> {
    if dtype != "float32" {
        return Err(PyValueError::new_err(format!(
            "path_solvers trace_sb_chains requires float32, got {dtype}"
        )));
    }
    let dev = device(device_type, device_index, stream)?;
    py.detach(|| unsafe {
        ops::trace_sb_chains(
            out_tris as *mut i32,
            tx_positions as *const f32,
            node_bounds as *const f32,
            node_meta as *const i32,
            tri_v0 as *const f32,
            tri_e1 as *const f32,
            tri_e2 as *const f32,
            num_tx,
            num_rays_padded,
            num_rays_logical,
            num_nodes,
            num_tris,
            max_depth,
            dev,
        )
    })
    .map_err(py_err)
}

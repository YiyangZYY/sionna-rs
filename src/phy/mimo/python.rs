//! `_native.phy.mimo`: PyO3 bindings to [`super::ops`].

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::ops;
use crate::python::{device, py_err};

macro_rules! dispatch_real {
    ($dtype:expr, $call:ident, ($($arg:expr),+)) => {
        match $dtype {
            "float32" => $call::<f32>($($arg),+).map_err(py_err),
            "float64" => $call::<f64>($($arg),+).map_err(py_err),
            other => Err(PyValueError::new_err(format!(
                "expected float32 or float64, got {other}"
            ))),
        }
    };
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn ml_logits(
    out_logits: u64,
    y: u64,
    h: u64,
    points: u64,
    prior: u64,
    work: u64,
    batch: usize,
    m: usize,
    s: usize,
    p: usize,
    maxlog: bool,
    dtype: &str,
    dev_kind: &str,
    dev_index: usize,
    stream: u64,
) -> PyResult<()> {
    let dev = device(dev_kind, dev_index, stream)?;
    fn run<T: crate::Real>(
        out_logits: u64,
        y: u64,
        h: u64,
        points: u64,
        prior: u64,
        work: u64,
        batch: usize,
        m: usize,
        s: usize,
        p: usize,
        maxlog: bool,
        dev: crate::Device,
    ) -> crate::Result<()> {
        unsafe {
            ops::ml_logits(
                out_logits as *mut T,
                y as *const T,
                h as *const T,
                points as *const T,
                prior as *const T,
                work as *mut T,
                batch,
                m,
                s,
                p,
                maxlog,
                dev,
            )
        }
    }
    dispatch_real!(
        dtype,
        run,
        (
            out_logits, y, h, points, prior, work, batch, m, s, p, maxlog, dev
        )
    )
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn kbest_search(
    out_dists: u64,
    out_inds: u64,
    y: u64,
    r: u64,
    points: u64,
    work_f: u64,
    work_i: u64,
    batch: usize,
    s: usize,
    k: usize,
    p: usize,
    is_complex: bool,
    dtype: &str,
    dev_kind: &str,
    dev_index: usize,
    stream: u64,
) -> PyResult<()> {
    let dev = device(dev_kind, dev_index, stream)?;
    fn run<T: crate::Real>(
        out_dists: u64,
        out_inds: u64,
        y: u64,
        r: u64,
        points: u64,
        work_f: u64,
        work_i: u64,
        batch: usize,
        s: usize,
        k: usize,
        p: usize,
        is_complex: bool,
        dev: crate::Device,
    ) -> crate::Result<()> {
        unsafe {
            ops::kbest_search(
                out_dists as *mut T,
                out_inds as *mut i32,
                y as *const T,
                r as *const T,
                points as *const T,
                work_f as *mut T,
                work_i as *mut i32,
                batch,
                s,
                k,
                p,
                is_complex,
                dev,
            )
        }
    }
    dispatch_real!(
        dtype,
        run,
        (
            out_dists, out_inds, y, r, points, work_f, work_i, batch, s, k, p, is_complex, dev
        )
    )
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn ep_loop(
    out_logits: u64,
    h_t_h: u64,
    h_t_y: u64,
    points: u64,
    work: u64,
    batch: usize,
    n: usize,
    p: usize,
    num_iter: usize,
    beta: f64,
    es: f64,
    prec: f64,
    dtype: &str,
    dev_kind: &str,
    dev_index: usize,
    stream: u64,
) -> PyResult<()> {
    let dev = device(dev_kind, dev_index, stream)?;
    fn run<T: crate::Real>(
        out_logits: u64,
        h_t_h: u64,
        h_t_y: u64,
        points: u64,
        work: u64,
        batch: usize,
        n: usize,
        p: usize,
        num_iter: usize,
        beta: f64,
        es: f64,
        prec: f64,
        dev: crate::Device,
    ) -> crate::Result<()> {
        unsafe {
            ops::ep_loop(
                out_logits as *mut T,
                h_t_h as *const T,
                h_t_y as *const T,
                points as *const T,
                work as *mut T,
                batch,
                n,
                p,
                num_iter,
                beta,
                es,
                prec,
                dev,
            )
        }
    }
    dispatch_real!(
        dtype,
        run,
        (
            out_logits, h_t_h, h_t_y, points, work, batch, n, p, num_iter, beta, es, prec, dev
        )
    )
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn mmse_pic_loop(
    out_llr_e: u64,
    y_mf: u64,
    g: u64,
    gr: u64,
    llr_a_init: u64,
    points: u64,
    work: u64,
    batch: usize,
    s: usize,
    num_bits: usize,
    num_iter: usize,
    maxlog: bool,
    epsilon: f64,
    dtype: &str,
    dev_kind: &str,
    dev_index: usize,
    stream: u64,
) -> PyResult<()> {
    let dev = device(dev_kind, dev_index, stream)?;
    fn run<T: crate::Real>(
        out_llr_e: u64,
        y_mf: u64,
        g: u64,
        gr: u64,
        llr_a_init: u64,
        points: u64,
        work: u64,
        batch: usize,
        s: usize,
        num_bits: usize,
        num_iter: usize,
        maxlog: bool,
        epsilon: f64,
        dev: crate::Device,
    ) -> crate::Result<()> {
        unsafe {
            ops::mmse_pic_loop(
                out_llr_e as *mut T,
                y_mf as *const T,
                g as *const T,
                gr as *const T,
                llr_a_init as *const T,
                points as *const T,
                work as *mut T,
                batch,
                s,
                num_bits,
                num_iter,
                maxlog,
                epsilon,
                dev,
            )
        }
    }
    dispatch_real!(
        dtype,
        run,
        (
            out_llr_e, y_mf, g, gr, llr_a_init, points, work, batch, s, num_bits, num_iter, maxlog,
            epsilon, dev
        )
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ml_logits, m)?)?;
    m.add_function(wrap_pyfunction!(kbest_search, m)?)?;
    m.add_function(wrap_pyfunction!(ep_loop, m)?)?;
    m.add_function(wrap_pyfunction!(mmse_pic_loop, m)?)
}

//! Reference CPU implementation of multi-bounce specular planar radio-map tracing.
//!
//! Follows `RadioMapSolver` in Sionna RT 2.2.1 (`sionna/rt/radio_map_solvers/radio_map_solver.py`).

use crate::rt::bvh::{BvhView, trace_closest_ray_view};

const GOLDEN_ANGLE: f32 = 2.399_963_1;

/// Plane and transmitter parameters for planar radio-map ray tracing.
#[derive(Clone, Copy, Debug)]
pub struct PlanarMapParams {
    pub plane_c: [f32; 3],
    pub plane_u: [f32; 3],
    pub plane_v: [f32; 3],
    pub plane_n: [f32; 3],
    pub inv_cs_x: f32,
    pub inv_cs_y: f32,
    pub half_sx: f32,
    pub half_sy: f32,
    pub tx_o: [f32; 3],
    pub inv_n: f32,
    pub nx: i32,
    pub ny: i32,
    pub max_depth: usize,
    pub max_obj_id: i32,
    pub coeff: f32,
}

impl PlanarMapParams {
    /// Unpacks the 17-float plane parameter buffer plus transmitter origin and dimensions.
    pub fn from_raw(
        pp: &[f32],
        tx_o: [f32; 3],
        nx: i32,
        ny: i32,
        max_depth: usize,
        max_obj_id: i32,
        coeff: f32,
    ) -> Self {
        Self {
            plane_c: [pp[0], pp[1], pp[2]],
            plane_u: [pp[3], pp[4], pp[5]],
            plane_v: [pp[6], pp[7], pp[8]],
            plane_n: [pp[9], pp[10], pp[11]],
            inv_cs_x: pp[12],
            inv_cs_y: pp[13],
            half_sx: pp[14],
            half_sy: pp[15],
            tx_o,
            inv_n: pp[16],
            nx,
            ny,
            max_depth,
            max_obj_id,
            coeff,
        }
    }
}

/// Traces a single Fibonacci ray `ray_idx` for up to `params.max_depth` specular bounces,
/// writing `(cell_idx, contrib)` into `out_cells[..max_depth]` and `out_contribs[..max_depth]`.
pub fn trace_planar_ray(
    view: &BvhView<'_>,
    ray_idx: usize,
    init_power: f32,
    obj_refl: &[f32],
    params: &PlanarMapParams,
    out_cells: &mut [i32],
    out_contribs: &mut [f32],
) {
    if init_power <= 1.0e-12 {
        return;
    }
    let rf = ray_idx as f32;
    let fy = 1.0 - 2.0 * (rf + 0.5) * params.inv_n;
    let fr = (1.0 - fy * fy).max(0.0).sqrt();
    let fphi = rf * GOLDEN_ANGLE;
    let mut o = params.tx_o;
    let mut d = [fr * fphi.cos(), fy, fr * fphi.sin()];
    let mut p = init_power;

    let pc = params.plane_c;
    let pu = params.plane_u;
    let pv = params.plane_v;
    let pn = params.plane_n;

    for depth in 0..=params.max_depth {
        let hit = trace_closest_ray_view(view, o, d, 1.0e-3, 1.0e9);
        if depth >= 1 {
            let denom = d[0] * pn[0] + d[1] * pn[1] + d[2] * pn[2];
            if denom.abs() > 1.0e-6 {
                let t_plane =
                    ((pc[0] - o[0]) * pn[0] + (pc[1] - o[1]) * pn[1] + (pc[2] - o[2]) * pn[2])
                        / denom;
                if t_plane > 1.0e-3 && (hit.obj_id < 0 || t_plane < hit.t) {
                    let px = o[0] + d[0] * t_plane - pc[0];
                    let py = o[1] + d[1] * t_plane - pc[1];
                    let pz = o[2] + d[2] * t_plane - pc[2];
                    let lx = px * pu[0] + py * pu[1] + pz * pu[2];
                    let ly = px * pv[0] + py * pv[1] + pz * pv[2];
                    let ix = ((lx + params.half_sx) * params.inv_cs_x).floor() as i32;
                    let iy = ((ly + params.half_sy) * params.inv_cs_y).floor() as i32;
                    if ix >= 0 && ix < params.nx && iy >= 0 && iy < params.ny {
                        out_cells[depth - 1] = iy * params.nx + ix;
                        out_contribs[depth - 1] = params.coeff * p / denom.abs().max(1.0e-2);
                    }
                }
            }
        }
        if depth == params.max_depth || hit.obj_id < 0 {
            break;
        }
        let oid = hit.obj_id.clamp(0, params.max_obj_id) as usize;
        p *= obj_refl[oid];
        if p <= 1.0e-12 {
            break;
        }
        let mut n = hit.normal;
        if d[0] * n[0] + d[1] * n[1] + d[2] * n[2] > 0.0 {
            n = [-n[0], -n[1], -n[2]];
        }
        let two_dn = 2.0 * (d[0] * n[0] + d[1] * n[1] + d[2] * n[2]);
        o = [
            o[0] + d[0] * hit.t,
            o[1] + d[1] * hit.t,
            o[2] + d[2] * hit.t,
        ];
        d = [
            d[0] - two_dn * n[0],
            d[1] - two_dn * n[1],
            d[2] - two_dn * n[2],
        ];
    }
}

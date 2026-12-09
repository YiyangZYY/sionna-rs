//! Exact Image Method for specular reflection (and thin-slab refraction) path refinement.
//!
//! Follows `ImageMethod` in Sionna RT 2.2.1's `sionna/rt/path_solvers/image_method.py`.
//!
//! Given a transmitter `tx`, receiver `rx`, and a candidate sequence of `k`
//! surface interactions `(plane_point, plane_normal, obj_id, interaction_type)`:
//! 1. Forward pass: reflect `tx` iteratively across each `SPECULAR` plane (leaving
//!    the virtual source unchanged for `REFRACTION` planes) to build mirror images
//!    `I_1, ..., I_k`.
//! 2. Backward pass: trace from `rx` toward `I_k`, intersect plane `k-1` to find
//!    exact vertex `P_{k-1}`, and continue back to `P_0`.
//! 3. Visibility pass: verify every segment `tx -> P_0 -> ... -> P_{k-1} -> rx`
//!    against the BVH so every reflection/refraction point lies on the actual
//!    mesh triangle with no unintended occlusion.

use crate::rt::bvh::{BvhView, trace_closest_ray_view, trace_occluded_ray_view};

/// Interaction type codes matching `sionna_rs.rt.constants.InteractionType`.
pub const INTERACTION_NONE: i32 = 0;
pub const INTERACTION_SPECULAR: i32 = 1;
pub const INTERACTION_DIFFUSE: i32 = 2;
pub const INTERACTION_REFRACTION: i32 = 4;

/// Ray-origin offset epsilon to prevent self-intersection.
const RAY_EPS: f32 = 1.0e-3;
/// Relative/absolute distance tolerance when validating an image-method vertex on the BVH.
const HIT_TOL: f32 = 5.0e-2;
/// Minimum cosine alignment between expected plane normal and hit triangle normal.
const NORMAL_COS_TOL: f32 = 0.99;

/// One candidate surface interaction plane.
#[derive(Clone, Copy, Debug)]
pub struct CandidateInteraction {
    pub point: [f32; 3],
    pub normal: [f32; 3],
    pub obj_id: i32,
    pub interaction_type: i32,
}

/// Validated multi-bounce path returned by the image method or shoot-and-bounce.
#[derive(Clone, Debug)]
pub struct ValidatedPath {
    pub vertices: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub obj_ids: Vec<i32>,
    pub interactions: Vec<i32>,
}

#[inline]
pub(crate) fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(crate) fn norm3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

/// Reflects point `p` across the plane `(plane_pt, unit_normal)`.
#[inline]
pub fn reflect_point(p: [f32; 3], plane_pt: [f32; 3], unit_normal: [f32; 3]) -> [f32; 3] {
    let d = dot3(sub3(p, plane_pt), unit_normal);
    sub3(p, scale3(unit_normal, 2.0 * d))
}

/// Refines a candidate chain of specular reflections / refractions via the Image Method
/// and validates every segment against `bvh`.
pub fn refine_specular_chain(
    bvh: BvhView<'_>,
    tx: [f32; 3],
    rx: [f32; 3],
    chain: &[CandidateInteraction],
) -> Option<ValidatedPath> {
    let depth = chain.len();
    if depth == 0 {
        return None;
    }

    // 1. Forward pass: mirror images I[0] = tx, I[s + 1] = reflect(I[s], plane_s).
    let mut images = Vec::with_capacity(depth + 1);
    images.push(tx);
    for c in chain {
        let prev = *images.last().unwrap();
        let next = if c.interaction_type == INTERACTION_SPECULAR {
            reflect_point(prev, c.point, c.normal)
        } else {
            prev
        };
        images.push(next);
    }

    // 2. Backward pass: intersect line (cur_target -> images[s + 1]) with plane s.
    let mut vertices = vec![[0.0f32; 3]; depth];
    let mut normals = vec![[0.0f32; 3]; depth];
    let mut cur_target = rx;
    for s in (0..depth).rev() {
        let c = chain[s];
        let img = images[s + 1];
        let seg = sub3(img, cur_target);
        let denom = dot3(seg, c.normal);
        if denom.abs() < 1.0e-8 {
            return None;
        }
        let t = dot3(sub3(c.point, cur_target), c.normal) / denom;
        if !(1.0e-5..1.0 - 1.0e-5).contains(&t) {
            return None;
        }
        let p = add3(cur_target, scale3(seg, t));
        vertices[s] = p;
        normals[s] = c.normal;
        cur_target = p;
    }

    // 3. Visibility & geometry validation against BVH.
    // Every segment start -> end must have no unintended obstruction, and each
    // interaction vertex must lie on the expected object and plane.
    for s in 0..depth {
        let start = if s == 0 { tx } else { vertices[s - 1] };
        let end = vertices[s];
        let diff = sub3(end, start);
        let dist = norm3(diff);
        if dist < 2.0 * RAY_EPS {
            return None;
        }
        let dir = scale3(diff, 1.0 / dist);
        let hit = trace_closest_ray_view(&bvh, start, dir, RAY_EPS, dist + HIT_TOL);
        if !hit.is_hit() {
            return None;
        }
        if (hit.t - dist).abs() > HIT_TOL {
            return None;
        }
        if hit.obj_id != chain[s].obj_id {
            return None;
        }
        // Check coplanarity (parallel normal) and orient normal toward incoming ray.
        let cos_n = dot3(hit.normal, chain[s].normal).abs();
        if cos_n < NORMAL_COS_TOL {
            return None;
        }
        let mut n = hit.normal;
        if dot3(n, dir) > 0.0 {
            n = scale3(n, -1.0);
        }
        normals[s] = n;
        // Snap vertex to exact BVH intersection point for numerical precision.
        vertices[s] = add3(start, scale3(dir, hit.t));
    }

    // Final segment: vertices[depth - 1] -> rx must be unoccluded.
    let last_v = vertices[depth - 1];
    let diff = sub3(rx, last_v);
    let dist = norm3(diff);
    if dist < 2.0 * RAY_EPS {
        return None;
    }
    let dir = scale3(diff, 1.0 / dist);
    if trace_occluded_ray_view(&bvh, last_v, dir, RAY_EPS, dist - RAY_EPS) {
        return None;
    }

    // Ensure reflected ray actually stays on the same side of the mirror plane
    // (prevents unphysical transmission-through-mirror artifacts).
    for s in 0..depth {
        let prev = if s == 0 { tx } else { vertices[s - 1] };
        let next = if s + 1 == depth { rx } else { vertices[s + 1] };
        let d_in = dot3(sub3(prev, vertices[s]), normals[s]);
        let d_out = dot3(sub3(next, vertices[s]), normals[s]);
        if chain[s].interaction_type == INTERACTION_SPECULAR {
            if d_in * d_out <= 0.0 {
                return None;
            }
        } else if chain[s].interaction_type == INTERACTION_REFRACTION && d_in * d_out >= 0.0 {
            return None;
        }
    }

    Some(ValidatedPath {
        vertices,
        normals,
        obj_ids: chain.iter().map(|c| c.obj_id).collect(),
        interactions: chain.iter().map(|c| c.interaction_type).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt::bvh::Bvh;

    fn floor_bvh() -> Bvh {
        // Large horizontal reflector at z = 0 spanning [-50, 50]^2.
        let verts = [
            [-50.0, -50.0, 0.0],
            [50.0, -50.0, 0.0],
            [50.0, 50.0, 0.0],
            [-50.0, 50.0, 0.0],
        ];
        let faces = [[0, 1, 2], [0, 2, 3]];
        let obj_ids = [0, 0];
        Bvh::build(&verts, &faces, &obj_ids)
    }

    #[test]
    fn single_specular_reflection_matches_analytic_midpoint() {
        let bvh = floor_bvh();
        let tx = [-3.0, 0.0, 2.0];
        let rx = [3.0, 0.0, 2.0];
        let chain = [CandidateInteraction {
            point: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            obj_id: 0,
            interaction_type: INTERACTION_SPECULAR,
        }];
        let path = refine_specular_chain(bvh.view(), tx, rx, &chain).expect("valid reflection");
        assert_eq!(path.vertices.len(), 1);
        assert!(path.vertices[0][0].abs() < 1e-4);
        assert!(path.vertices[0][1].abs() < 1e-4);
        assert!(path.vertices[0][2].abs() < 1e-4);
    }

    #[test]
    fn double_specular_reflection_between_parallel_walls() {
        // Two walls at y = -5 (obj 0) and y = +5 (obj 1).
        let verts = [
            [-50.0, -5.0, -50.0],
            [50.0, -5.0, -50.0],
            [50.0, -5.0, 50.0],
            [-50.0, -5.0, 50.0],
            [-50.0, 5.0, -50.0],
            [50.0, 5.0, -50.0],
            [50.0, 5.0, 50.0],
            [-50.0, 5.0, 50.0],
        ];
        let faces = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let obj_ids = [0, 0, 1, 1];
        let bvh = Bvh::build(&verts, &faces, &obj_ids);

        let tx = [0.0, 0.0, 0.0];
        let rx = [20.0, 0.0, 0.0];
        let chain = [
            CandidateInteraction {
                point: [0.0, -5.0, 0.0],
                normal: [0.0, 1.0, 0.0],
                obj_id: 0,
                interaction_type: INTERACTION_SPECULAR,
            },
            CandidateInteraction {
                point: [0.0, 5.0, 0.0],
                normal: [0.0, -1.0, 0.0],
                obj_id: 1,
                interaction_type: INTERACTION_SPECULAR,
            },
        ];
        let path = refine_specular_chain(bvh.view(), tx, rx, &chain).expect("valid 2-bounce");
        assert_eq!(path.vertices.len(), 2);
        // Mirror distance in y is 5 + 10 + 5 = 20, x = 20 => hit1 at x=5, y=-5; hit2 at x=15, y=+5.
        assert!((path.vertices[0][0] - 5.0).abs() < 1e-3);
        assert!((path.vertices[0][1] + 5.0).abs() < 1e-3);
        assert!((path.vertices[1][0] - 15.0).abs() < 1e-3);
        assert!((path.vertices[1][1] - 5.0).abs() < 1e-3);
    }

    #[test]
    fn occluded_reflection_is_rejected() {
        // Floor at z = 0 (obj 0) plus blocker at x = -1.5, z in [0.0, 5.0] (obj 1).
        let verts = [
            [-50.0, -50.0, 0.0],
            [50.0, -50.0, 0.0],
            [50.0, 50.0, 0.0],
            [-50.0, 50.0, 0.0],
            [-1.5, -10.0, 0.0],
            [-1.5, 10.0, 0.0],
            [-1.5, 10.0, 5.0],
            [-1.5, -10.0, 5.0],
        ];
        let faces = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let obj_ids = [0, 0, 1, 1];
        let bvh = Bvh::build(&verts, &faces, &obj_ids);

        let tx = [-3.0, 0.0, 2.0];
        let rx = [3.0, 0.0, 2.0];
        let chain = [CandidateInteraction {
            point: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 1.0],
            obj_id: 0,
            interaction_type: INTERACTION_SPECULAR,
        }];
        assert!(refine_specular_chain(bvh.view(), tx, rx, &chain).is_none());
    }
}

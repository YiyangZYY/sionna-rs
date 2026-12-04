//! Flattened GPU-friendly SAH-binned BVH with pre-order stackless escape links.
//!
//! Reference implementation for the ray-tracing acceleration structure
//! (corresponding to Sionna RT's scene ray-triangle intersection backend).
//!
//! Layout (identical on CPU and CUDA):
//! - `node_bounds`: `[num_nodes, 6]` `f32` (`min_x, min_y, min_z, max_x, max_y, max_z`);
//! - `node_meta`: `[num_nodes, 3]` `i32`:
//!   - internal node `i`: `[left_child, right_child, escape_idx]` (`left_child == i + 1`,
//!     `right_child >= 0`);
//!   - leaf node `i`: `[tri_start, -tri_count, escape_idx]` (`-tri_count < 0`);
//! - `tri_v0`, `tri_e1`, `tri_e2`: `[num_tris, 3]` `f32` (reordered so each leaf's
//!   triangles are contiguous);
//! - `tri_ids`: `[num_tris, 2]` `i32` (`[object_id, prim_id]`).
//!
//! Pre-order DFS layout with `escape_idx` supports both:
//! - iterative stack-based near-child-first traversal on CPU (`[i32; 64]`), and
//! - zero-stack traversal on GPU (`cur = cur + 1` on internal hit, `escape_idx` on miss/leaf).

use super::aabb::{Aabb, safe_inv_dir};

/// Maximum triangles per leaf before splitting.
const LEAF_THRESHOLD: usize = 4;
/// Number of SAH bins per axis.
const NUM_BINS: usize = 12;
/// Parallel-ray determinant epsilon for Möller–Trumbore intersection.
const DET_EPS: f32 = 1.0e-12;
/// Traversal stack depth on CPU (handles unbalanced trees up to depth 64).
const STACK_SIZE: usize = 64;

/// Flattened, GPU-friendly BVH owning its flat arrays.
#[derive(Clone, Debug)]
pub struct Bvh {
    pub num_nodes: usize,
    pub num_tris: usize,
    pub node_bounds: Vec<f32>, // [num_nodes * 6]
    pub node_meta: Vec<i32>,   // [num_nodes * 3]
    pub tri_v0: Vec<f32>,      // [num_tris * 3]
    pub tri_e1: Vec<f32>,      // [num_tris * 3]
    pub tri_e2: Vec<f32>,      // [num_tris * 3]
    pub tri_ids: Vec<i32>,     // [num_tris * 2]
}

/// Borrowed view over flat BVH buffers (used by `ops.rs` to traverse PyTorch tensors
/// in-place on CPU without copying).
#[derive(Clone, Copy, Debug)]
pub struct BvhView<'a> {
    pub num_nodes: usize,
    pub num_tris: usize,
    pub node_bounds: &'a [f32],
    pub node_meta: &'a [i32],
    pub tri_v0: &'a [f32],
    pub tri_e1: &'a [f32],
    pub tri_e2: &'a [f32],
    pub tri_ids: &'a [i32],
}

impl Bvh {
    /// Borrows this BVH as a [`BvhView`].
    pub fn view(&self) -> BvhView<'_> {
        BvhView {
            num_nodes: self.num_nodes,
            num_tris: self.num_tris,
            node_bounds: &self.node_bounds,
            node_meta: &self.node_meta,
            tri_v0: &self.tri_v0,
            tri_e1: &self.tri_e1,
            tri_e2: &self.tri_e2,
            tri_ids: &self.tri_ids,
        }
    }

    /// Builds a SAH-binned pre-order BVH from triangle mesh buffers.
    ///
    /// `faces[i]` indexes into `vertices`; `obj_ids[i]` is the object ID for face `i`,
    /// while `prim_id` is its original face index `i as i32`.
    pub fn build(vertices: &[[f32; 3]], faces: &[[u32; 3]], obj_ids: &[i32]) -> Self {
        assert_eq!(
            faces.len(),
            obj_ids.len(),
            "faces and obj_ids must have equal length"
        );
        let num_tris = faces.len();
        if num_tris == 0 {
            return Self {
                num_nodes: 0,
                num_tris: 0,
                node_bounds: Vec::new(),
                node_meta: Vec::new(),
                tri_v0: Vec::new(),
                tri_e1: Vec::new(),
                tri_e2: Vec::new(),
                tri_ids: Vec::new(),
            };
        }

        // Precompute per-triangle AABB and centroid once.
        let mut tri_aabbs = Vec::with_capacity(num_tris);
        let mut tri_centroids = Vec::with_capacity(num_tris);
        for f in faces {
            let v0 = vertices[f[0] as usize];
            let v1 = vertices[f[1] as usize];
            let v2 = vertices[f[2] as usize];
            let mut b = Aabb::empty();
            b.grow_point(v0);
            b.grow_point(v1);
            b.grow_point(v2);
            tri_centroids.push(b.centroid());
            tri_aabbs.push(b);
        }

        let mut order: Vec<usize> = (0..num_tris).collect();
        let est_nodes = 2 * num_tris;
        let mut node_bounds = Vec::with_capacity(est_nodes * 6);
        let mut node_meta = Vec::with_capacity(est_nodes * 3);

        build_recursive(
            &tri_aabbs,
            &tri_centroids,
            &mut order,
            0,
            &mut node_bounds,
            &mut node_meta,
        );
        fill_escape(&mut node_meta, 0, -1);

        // Reorder triangles into leaf-contiguous flat arrays.
        let mut tri_v0 = Vec::with_capacity(num_tris * 3);
        let mut tri_e1 = Vec::with_capacity(num_tris * 3);
        let mut tri_e2 = Vec::with_capacity(num_tris * 3);
        let mut tri_ids = Vec::with_capacity(num_tris * 2);
        for &orig_idx in &order {
            let f = faces[orig_idx];
            let v0 = vertices[f[0] as usize];
            let v1 = vertices[f[1] as usize];
            let v2 = vertices[f[2] as usize];
            tri_v0.extend_from_slice(&v0);
            tri_e1.extend_from_slice(&sub3(v1, v0));
            tri_e2.extend_from_slice(&sub3(v2, v0));
            tri_ids.push(obj_ids[orig_idx]);
            tri_ids.push(orig_idx as i32);
        }

        let num_nodes = node_meta.len() / 3;
        Self {
            num_nodes,
            num_tris,
            node_bounds,
            node_meta,
            tri_v0,
            tri_e1,
            tri_e2,
            tri_ids,
        }
    }
}

/// Closest-hit ray intersection result.
///
/// On miss: `t = f32::INFINITY`, `obj_id = -1`, `prim_id = -1`, `u = v = 0`, `normal = [0; 3]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClosestHit {
    pub t: f32,
    pub u: f32,
    pub v: f32,
    pub obj_id: i32,
    pub prim_id: i32,
    pub normal: [f32; 3],
}

impl ClosestHit {
    /// Sentinel value representing no intersection.
    #[inline]
    pub fn miss() -> Self {
        Self {
            t: f32::INFINITY,
            u: 0.0,
            v: 0.0,
            obj_id: -1,
            prim_id: -1,
            normal: [0.0, 0.0, 0.0],
        }
    }

    /// Whether the ray hit a triangle.
    #[inline]
    pub fn is_hit(&self) -> bool {
        self.prim_id >= 0
    }
}

// ---------------------------------------------------------------------------
// 3D vector helpers

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len2 = dot3(v, v);
    if len2 > 0.0 {
        let inv = 1.0 / len2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 0.0, 0.0]
    }
}

// ---------------------------------------------------------------------------
// SAH-binned pre-order builder

fn build_recursive(
    tri_aabbs: &[Aabb],
    tri_centroids: &[[f32; 3]],
    order: &mut [usize],
    tri_start: usize,
    node_bounds: &mut Vec<f32>,
    node_meta: &mut Vec<i32>,
) -> usize {
    let node_idx = node_meta.len() / 3;
    node_bounds.extend_from_slice(&[0.0; 6]);
    node_meta.extend_from_slice(&[0, 0, -1]);

    let mut bounds = Aabb::empty();
    let mut centroid_bounds = Aabb::empty();
    for &idx in order.iter() {
        bounds.grow_aabb(tri_aabbs[idx]);
        centroid_bounds.grow_point(tri_centroids[idx]);
    }
    let b_off = node_idx * 6;
    node_bounds[b_off..b_off + 3].copy_from_slice(&bounds.min);
    node_bounds[b_off + 3..b_off + 6].copy_from_slice(&bounds.max);

    if order.len() <= LEAF_THRESHOLD {
        node_meta[node_idx * 3] = tri_start as i32;
        node_meta[node_idx * 3 + 1] = -(order.len() as i32);
        return node_idx;
    }

    // Evaluate SAH across all 3 axes using NUM_BINS uniform bins.
    let mut best_cost = f32::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split = 0.0f32;
    let mut found_split = false;

    for axis in 0..3 {
        let c_min = centroid_bounds.min[axis];
        let extent = centroid_bounds.max[axis] - c_min;
        if extent <= 1.0e-7 {
            continue;
        }
        let inv_extent = (NUM_BINS as f32) / extent;

        let mut bin_counts = [0u32; NUM_BINS];
        let mut bin_bounds = [Aabb::empty(); NUM_BINS];
        for &idx in order.iter() {
            let b = (((tri_centroids[idx][axis] - c_min) * inv_extent) as isize)
                .clamp(0, (NUM_BINS - 1) as isize) as usize;
            bin_counts[b] += 1;
            bin_bounds[b].grow_aabb(tri_aabbs[idx]);
        }

        // Prefix sweeps from left and right for the NUM_BINS - 1 split planes.
        let mut left_area = [0.0f32; NUM_BINS - 1];
        let mut left_count = [0u32; NUM_BINS - 1];
        let mut acc_box = Aabb::empty();
        let mut acc_cnt = 0u32;
        for i in 0..(NUM_BINS - 1) {
            acc_cnt += bin_counts[i];
            acc_box.grow_aabb(bin_bounds[i]);
            left_count[i] = acc_cnt;
            left_area[i] = acc_box.surface_area();
        }

        let mut acc_box = Aabb::empty();
        let mut acc_cnt = 0u32;
        for i in (0..(NUM_BINS - 1)).rev() {
            acc_cnt += bin_counts[i + 1];
            acc_box.grow_aabb(bin_bounds[i + 1]);
            if left_count[i] == 0 || acc_cnt == 0 {
                continue;
            }
            let cost =
                (left_count[i] as f32) * left_area[i] + (acc_cnt as f32) * acc_box.surface_area();
            if cost < best_cost {
                best_cost = cost;
                best_axis = axis;
                best_split = c_min + ((i + 1) as f32) * (extent / (NUM_BINS as f32));
                found_split = true;
            }
        }
    }

    let mid = if found_split {
        let mut i = 0usize;
        let mut j = order.len();
        while i < j {
            if tri_centroids[order[i]][best_axis] < best_split {
                i += 1;
            } else {
                j -= 1;
                order.swap(i, j);
            }
        }
        if i == 0 || i == order.len() {
            order.len() / 2
        } else {
            i
        }
    } else {
        // Coincident centroids: split at midpoint so leaves stay bounded.
        order.len() / 2
    };

    let (left_slice, right_slice) = order.split_at_mut(mid);
    let left_idx = build_recursive(
        tri_aabbs,
        tri_centroids,
        left_slice,
        tri_start,
        node_bounds,
        node_meta,
    );
    debug_assert_eq!(left_idx, node_idx + 1);
    let right_idx = build_recursive(
        tri_aabbs,
        tri_centroids,
        right_slice,
        tri_start + mid,
        node_bounds,
        node_meta,
    );
    node_meta[node_idx * 3] = left_idx as i32;
    node_meta[node_idx * 3 + 1] = right_idx as i32;
    node_idx
}

/// Populates `escape_idx` (`node_meta[i * 3 + 2]`) for stackless pre-order traversal.
fn fill_escape(node_meta: &mut [i32], node_idx: usize, escape: i32) {
    node_meta[node_idx * 3 + 2] = escape;
    let left_or_start = node_meta[node_idx * 3];
    let right_or_neg_cnt = node_meta[node_idx * 3 + 1];
    if right_or_neg_cnt >= 0 {
        fill_escape(node_meta, left_or_start as usize, right_or_neg_cnt);
        fill_escape(node_meta, right_or_neg_cnt as usize, escape);
    }
}

// ---------------------------------------------------------------------------
// Möller–Trumbore ray-triangle intersection

/// Two-sided Möller–Trumbore ray-triangle intersection in `(t_min, t_max)`.
///
/// Returns `Some((t, u, v))` where hit point is `v0 + u * e1 + v * e2`, or `None`.
#[inline]
pub fn intersect_triangle(
    orig: [f32; 3],
    dir: [f32; 3],
    v0: [f32; 3],
    e1: [f32; 3],
    e2: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> Option<(f32, f32, f32)> {
    let pvec = cross3(dir, e2);
    let det = dot3(e1, pvec);
    if det.abs() < DET_EPS {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = sub3(orig, v0);
    let u = dot3(tvec, pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = cross3(tvec, e1);
    let v = dot3(dir, qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = dot3(e2, qvec) * inv_det;
    if t > t_min && t < t_max {
        Some((t, u, v))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Iterative stack-based CPU traversal

#[inline]
fn node_aabb(node_bounds: &[f32], node_idx: usize) -> Aabb {
    let o = node_idx * 6;
    Aabb {
        min: [node_bounds[o], node_bounds[o + 1], node_bounds[o + 2]],
        max: [node_bounds[o + 3], node_bounds[o + 4], node_bounds[o + 5]],
    }
}

#[inline]
fn load_vec3(buf: &[f32], idx: usize) -> [f32; 3] {
    let o = idx * 3;
    [buf[o], buf[o + 1], buf[o + 2]]
}

/// Traces a single closest-hit ray against a borrowed [`BvhView`].
pub fn trace_closest_ray_view(
    bvh: &BvhView<'_>,
    orig: [f32; 3],
    dir: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> ClosestHit {
    if bvh.num_nodes == 0 || bvh.num_tris == 0 {
        return ClosestHit::miss();
    }
    let inv_dir = safe_inv_dir(dir);
    if node_aabb(bvh.node_bounds, 0)
        .intersect_ray(orig, inv_dir, t_min, t_max)
        .is_none()
    {
        return ClosestHit::miss();
    }

    let mut best_t = t_max;
    let mut best_u = 0.0f32;
    let mut best_v = 0.0f32;
    let mut best_tri: i32 = -1;

    let mut stack = [0i32; STACK_SIZE];
    let mut sp = 1usize;
    stack[0] = 0;

    while sp > 0 {
        sp -= 1;
        let node_idx = stack[sp] as usize;
        let m0 = bvh.node_meta[node_idx * 3];
        let m1 = bvh.node_meta[node_idx * 3 + 1];

        if m1 < 0 {
            // Leaf node: test contiguous triangles [m0 .. m0 + (-m1)].
            let start = m0 as usize;
            let count = (-m1) as usize;
            for tri in start..(start + count) {
                let v0 = load_vec3(bvh.tri_v0, tri);
                let e1 = load_vec3(bvh.tri_e1, tri);
                let e2 = load_vec3(bvh.tri_e2, tri);
                if let Some((t, u, v)) = intersect_triangle(orig, dir, v0, e1, e2, t_min, best_t) {
                    best_t = t;
                    best_u = u;
                    best_v = v;
                    best_tri = tri as i32;
                }
            }
        } else {
            let left = m0 as usize;
            let right = m1 as usize;
            let hit_l =
                node_aabb(bvh.node_bounds, left).intersect_ray(orig, inv_dir, t_min, best_t);
            let hit_r =
                node_aabb(bvh.node_bounds, right).intersect_ray(orig, inv_dir, t_min, best_t);

            // Push far child first so near child is popped next.
            match (hit_l, hit_r) {
                (Some(tl), Some(tr)) => {
                    if sp + 2 <= STACK_SIZE {
                        if tl <= tr {
                            stack[sp] = right as i32;
                            stack[sp + 1] = left as i32;
                        } else {
                            stack[sp] = left as i32;
                            stack[sp + 1] = right as i32;
                        }
                        sp += 2;
                    }
                }
                (Some(_), None) => {
                    if sp < STACK_SIZE {
                        stack[sp] = left as i32;
                        sp += 1;
                    }
                }
                (None, Some(_)) => {
                    if sp < STACK_SIZE {
                        stack[sp] = right as i32;
                        sp += 1;
                    }
                }
                (None, None) => {}
            }
        }
    }

    if best_tri < 0 {
        return ClosestHit::miss();
    }
    let tri = best_tri as usize;
    let e1 = load_vec3(bvh.tri_e1, tri);
    let e2 = load_vec3(bvh.tri_e2, tri);
    ClosestHit {
        t: best_t,
        u: best_u,
        v: best_v,
        obj_id: bvh.tri_ids[tri * 2],
        prim_id: bvh.tri_ids[tri * 2 + 1],
        normal: normalize3(cross3(e1, e2)),
    }
}

/// Traces a single occlusion (any-hit) ray against a borrowed [`BvhView`].
///
/// Exits immediately on the first intersection in `(t_min, t_max)`.
pub fn trace_occluded_ray_view(
    bvh: &BvhView<'_>,
    orig: [f32; 3],
    dir: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> bool {
    if bvh.num_nodes == 0 || bvh.num_tris == 0 {
        return false;
    }
    let inv_dir = safe_inv_dir(dir);
    if node_aabb(bvh.node_bounds, 0)
        .intersect_ray(orig, inv_dir, t_min, t_max)
        .is_none()
    {
        return false;
    }

    let mut stack = [0i32; STACK_SIZE];
    let mut sp = 1usize;
    stack[0] = 0;

    while sp > 0 {
        sp -= 1;
        let node_idx = stack[sp] as usize;
        let m0 = bvh.node_meta[node_idx * 3];
        let m1 = bvh.node_meta[node_idx * 3 + 1];

        if m1 < 0 {
            let start = m0 as usize;
            let count = (-m1) as usize;
            for tri in start..(start + count) {
                let v0 = load_vec3(bvh.tri_v0, tri);
                let e1 = load_vec3(bvh.tri_e1, tri);
                let e2 = load_vec3(bvh.tri_e2, tri);
                if intersect_triangle(orig, dir, v0, e1, e2, t_min, t_max).is_some() {
                    return true;
                }
            }
        } else {
            let left = m0 as usize;
            let right = m1 as usize;
            if node_aabb(bvh.node_bounds, left)
                .intersect_ray(orig, inv_dir, t_min, t_max)
                .is_some()
                && sp < STACK_SIZE
            {
                stack[sp] = left as i32;
                sp += 1;
            }
            if node_aabb(bvh.node_bounds, right)
                .intersect_ray(orig, inv_dir, t_min, t_max)
                .is_some()
                && sp < STACK_SIZE
            {
                stack[sp] = right as i32;
                sp += 1;
            }
        }
    }
    false
}

/// Traces a single closest-hit ray against `bvh`.
pub fn trace_closest_ray(
    bvh: &Bvh,
    orig: [f32; 3],
    dir: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> ClosestHit {
    trace_closest_ray_view(&bvh.view(), orig, dir, t_min, t_max)
}

/// Traces a single occlusion ray against `bvh` (early exit on any hit in `(t_min, t_max)`).
pub fn trace_occluded_ray(
    bvh: &Bvh,
    orig: [f32; 3],
    dir: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> bool {
    trace_occluded_ray_view(&bvh.view(), orig, dir, t_min, t_max)
}

// ---------------------------------------------------------------------------
// Tests

#[cfg(test)]
mod tests {
    use super::*;

    /// Stackless traversal on CPU using `escape_idx`, mirroring the CUDA kernel.
    fn trace_closest_stackless(
        bvh: &Bvh,
        orig: [f32; 3],
        dir: [f32; 3],
        t_min: f32,
        t_max: f32,
    ) -> ClosestHit {
        if bvh.num_nodes == 0 || bvh.num_tris == 0 {
            return ClosestHit::miss();
        }
        let inv_dir = safe_inv_dir(dir);
        let mut best_t = t_max;
        let mut best_u = 0.0f32;
        let mut best_v = 0.0f32;
        let mut best_tri: i32 = -1;
        let mut cur: i32 = 0;

        while cur >= 0 {
            let idx = cur as usize;
            let m0 = bvh.node_meta[idx * 3];
            let m1 = bvh.node_meta[idx * 3 + 1];
            let esc = bvh.node_meta[idx * 3 + 2];
            let hit = node_aabb(&bvh.node_bounds, idx)
                .intersect_ray(orig, inv_dir, t_min, best_t)
                .is_some();
            if m1 < 0 {
                if hit {
                    let start = m0 as usize;
                    let count = (-m1) as usize;
                    for tri in start..(start + count) {
                        let v0 = load_vec3(&bvh.tri_v0, tri);
                        let e1 = load_vec3(&bvh.tri_e1, tri);
                        let e2 = load_vec3(&bvh.tri_e2, tri);
                        if let Some((t, u, v)) =
                            intersect_triangle(orig, dir, v0, e1, e2, t_min, best_t)
                        {
                            best_t = t;
                            best_u = u;
                            best_v = v;
                            best_tri = tri as i32;
                        }
                    }
                }
                cur = esc;
            } else if hit {
                cur += 1;
            } else {
                cur = esc;
            }
        }

        if best_tri < 0 {
            return ClosestHit::miss();
        }
        let tri = best_tri as usize;
        let e1 = load_vec3(&bvh.tri_e1, tri);
        let e2 = load_vec3(&bvh.tri_e2, tri);
        ClosestHit {
            t: best_t,
            u: best_u,
            v: best_v,
            obj_id: bvh.tri_ids[tri * 2],
            prim_id: bvh.tri_ids[tri * 2 + 1],
            normal: normalize3(cross3(e1, e2)),
        }
    }

    fn brute_force_closest(
        vertices: &[[f32; 3]],
        faces: &[[u32; 3]],
        obj_ids: &[i32],
        orig: [f32; 3],
        dir: [f32; 3],
        t_min: f32,
        t_max: f32,
    ) -> ClosestHit {
        let mut best = ClosestHit::miss();
        let mut best_t = t_max;
        for (i, f) in faces.iter().enumerate() {
            let v0 = vertices[f[0] as usize];
            let v1 = vertices[f[1] as usize];
            let v2 = vertices[f[2] as usize];
            let e1 = sub3(v1, v0);
            let e2 = sub3(v2, v0);
            if let Some((t, u, v)) = intersect_triangle(orig, dir, v0, e1, e2, t_min, best_t) {
                best_t = t;
                best = ClosestHit {
                    t,
                    u,
                    v,
                    obj_id: obj_ids[i],
                    prim_id: i as i32,
                    normal: normalize3(cross3(e1, e2)),
                };
            }
        }
        best
    }

    #[test]
    fn single_triangle_hit_and_miss() {
        let verts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let faces = [[0, 1, 2]];
        let obj_ids = [7];
        let bvh = Bvh::build(&verts, &faces, &obj_ids);

        // Front hit at (0.25, 0.25, 0) from z = 2
        let hit = trace_closest_ray(&bvh, [0.25, 0.25, 2.0], [0.0, 0.0, -1.0], 1e-4, 1e6);
        assert!(hit.is_hit());
        assert!((hit.t - 2.0).abs() < 1e-5);
        assert!((hit.u - 0.25).abs() < 1e-5);
        assert!((hit.v - 0.25).abs() < 1e-5);
        assert_eq!(hit.obj_id, 7);
        assert_eq!(hit.prim_id, 0);
        assert!((hit.normal[2] - 1.0).abs() < 1e-5);

        // Back-side hit (two-sided)
        let back = trace_closest_ray(&bvh, [0.25, 0.25, -2.0], [0.0, 0.0, 1.0], 1e-4, 1e6);
        assert!(back.is_hit());
        assert!((back.t - 2.0).abs() < 1e-5);

        // Miss outside triangle
        let miss = trace_closest_ray(&bvh, [0.8, 0.8, 2.0], [0.0, 0.0, -1.0], 1e-4, 1e6);
        assert!(!miss.is_hit());
        assert_eq!(miss.obj_id, -1);
        assert_eq!(miss.prim_id, -1);
        assert!(miss.t.is_infinite());
    }

    #[test]
    fn cube_enclosure_all_six_directions() {
        // Unit cube [-1, 1]^3 with 12 triangles (6 faces)
        let verts = [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ];
        let faces = [
            [0, 2, 1],
            [0, 3, 2], // -Z
            [4, 5, 6],
            [4, 6, 7], // +Z
            [0, 1, 5],
            [0, 5, 4], // -Y
            [2, 3, 7],
            [2, 7, 6], // +Y
            [0, 4, 7],
            [0, 7, 3], // -X
            [1, 2, 6],
            [1, 6, 5], // +X
        ];
        let obj_ids = [1; 12];
        let bvh = Bvh::build(&verts, &faces, &obj_ids);

        let dirs = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        for dir in dirs {
            let hit = trace_closest_ray(&bvh, [0.1, -0.2, 0.3], dir, 1e-4, 100.0);
            assert!(hit.is_hit(), "ray {dir:?} must hit enclosing cube");
            assert!(trace_occluded_ray(&bvh, [0.1, -0.2, 0.3], dir, 1e-4, 100.0));
            // Distance from (0.1, -0.2, 0.3) to wall along `dir`
            let expected_t = if dir[0] > 0.0 {
                0.9
            } else if dir[0] < 0.0 {
                1.1
            } else if dir[1] > 0.0 {
                1.2
            } else if dir[1] < 0.0 {
                0.8
            } else if dir[2] > 0.0 {
                0.7
            } else {
                1.3
            };
            assert!(
                (hit.t - expected_t).abs() < 1e-5,
                "dir={dir:?} got t={} expected {expected_t}",
                hit.t
            );
        }
    }

    #[test]
    fn multi_object_scene_and_occlusion_range() {
        // Two parallel walls at z = 2 (obj 10) and z = 5 (obj 20)
        let verts = [
            [-2.0, -2.0, 2.0],
            [2.0, -2.0, 2.0],
            [0.0, 2.0, 2.0],
            [-2.0, -2.0, 5.0],
            [2.0, -2.0, 5.0],
            [0.0, 2.0, 5.0],
        ];
        let faces = [[0, 1, 2], [3, 4, 5]];
        let obj_ids = [10, 20];
        let bvh = Bvh::build(&verts, &faces, &obj_ids);

        // Closest hit is z = 2 (obj 10)
        let hit = trace_closest_ray(&bvh, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1e-4, 100.0);
        assert_eq!(hit.obj_id, 10);
        assert_eq!(hit.prim_id, 0);
        assert!((hit.t - 2.0).abs() < 1e-5);

        // Starting past first wall (t_min = 2.5) hits second wall (obj 20)
        let hit2 = trace_closest_ray(&bvh, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.5, 100.0);
        assert_eq!(hit2.obj_id, 20);
        assert_eq!(hit2.prim_id, 1);
        assert!((hit2.t - 5.0).abs() < 1e-5);

        // Segment ending before first wall (t_max = 1.5) is not occluded
        assert!(!trace_occluded_ray(
            &bvh,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            1e-4,
            1.5
        ));
        // Segment reaching z = 3 is occluded
        assert!(trace_occluded_ray(
            &bvh,
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            1e-4,
            3.0
        ));
    }

    #[test]
    fn parallel_and_grazing_rays_do_not_nan() {
        let verts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let faces = [[0, 1, 2]];
        let obj_ids = [0];
        let bvh = Bvh::build(&verts, &faces, &obj_ids);

        // Parallel to triangle plane
        let par = trace_closest_ray(&bvh, [0.2, 0.2, 0.0], [1.0, 0.0, 0.0], 1e-4, 100.0);
        assert!(!par.is_hit());
        assert!(!trace_occluded_ray(
            &bvh,
            [0.2, 0.2, 0.0],
            [1.0, 0.0, 0.0],
            1e-4,
            100.0
        ));

        // Grazing right along vertex/edge
        let edge = trace_closest_ray(&bvh, [0.5, 0.0, 1.0], [0.0, 0.0, -1.0], 1e-4, 100.0);
        assert!(edge.is_hit());
        assert!((edge.t - 1.0).abs() < 1e-5);
    }

    #[test]
    fn random_200_triangle_mesh_matches_brute_force_and_stackless() {
        // Deterministic LCG PRNG (no external crate needed).
        let mut state = 0x5EED_CAFE_1234_5678u64;
        let mut next_f32 = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bits = (state >> 40) as u32;
            (bits as f32) / ((1u32 << 24) as f32)
        };

        let num_tris = 200;
        let mut verts = Vec::with_capacity(num_tris * 3);
        let mut faces = Vec::with_capacity(num_tris);
        let mut obj_ids = Vec::with_capacity(num_tris);
        for i in 0..num_tris {
            let cx = (next_f32() - 0.5) * 20.0;
            let cy = (next_f32() - 0.5) * 20.0;
            let cz = (next_f32() - 0.5) * 20.0;
            let base = (i * 3) as u32;
            for _ in 0..3 {
                verts.push([
                    cx + (next_f32() - 0.5) * 3.0,
                    cy + (next_f32() - 0.5) * 3.0,
                    cz + (next_f32() - 0.5) * 3.0,
                ]);
            }
            faces.push([base, base + 1, base + 2]);
            obj_ids.push((i % 7) as i32);
        }

        let bvh = Bvh::build(&verts, &faces, &obj_ids);
        let mut hit_count = 0usize;

        for _ in 0..500 {
            let orig = [
                (next_f32() - 0.5) * 24.0,
                (next_f32() - 0.5) * 24.0,
                (next_f32() - 0.5) * 24.0,
            ];
            let dir = normalize3([next_f32() - 0.5, next_f32() - 0.5, next_f32() - 0.5]);
            let t_min = 1e-4;
            let t_max = 50.0;

            let bf = brute_force_closest(&verts, &faces, &obj_ids, orig, dir, t_min, t_max);
            let stacked = trace_closest_ray(&bvh, orig, dir, t_min, t_max);
            let stackless = trace_closest_stackless(&bvh, orig, dir, t_min, t_max);
            let occ = trace_occluded_ray(&bvh, orig, dir, t_min, t_max);

            assert_eq!(stacked.is_hit(), bf.is_hit());
            assert_eq!(stackless.is_hit(), bf.is_hit());
            assert_eq!(occ, bf.is_hit());
            if bf.is_hit() {
                hit_count += 1;
                assert_eq!(stacked.prim_id, bf.prim_id);
                assert_eq!(stacked.obj_id, bf.obj_id);
                assert!((stacked.t - bf.t).abs() < 1e-4);
                assert_eq!(stackless.prim_id, bf.prim_id);
                assert_eq!(stackless.obj_id, bf.obj_id);
                assert!((stackless.t - bf.t).abs() < 1e-4);
            }
        }
        assert!(hit_count >= 25, "expected plenty of hits, got {hit_count}");
    }
}

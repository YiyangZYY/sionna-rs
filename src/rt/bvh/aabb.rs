//! Axis-aligned bounding box (AABB) for BVH construction and ray traversal.
//!
//! Reference implementation for the BVH engine (`sionna.rt` scene acceleration).
//! Slab-method ray-box intersection avoids NaNs on axis-aligned rays.

/// Axis-aligned bounding box stored as `[min_x, min_y, min_z]` and `[max_x, max_y, max_z]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// Safe reciprocal of a ray direction for branchless slab tests.
///
/// Near-zero components are clamped to `±1e30` so `(bound - orig) * inv_dir`
/// never produces `0.0 * inf = NaN`.
#[inline]
pub fn safe_inv_dir(dir: [f32; 3]) -> [f32; 3] {
    let inv = |d: f32| {
        if d.abs() >= 1.0e-30 {
            1.0 / d
        } else if d.is_sign_negative() {
            -1.0e30
        } else {
            1.0e30
        }
    };
    [inv(dir[0]), inv(dir[1]), inv(dir[2])]
}

impl Aabb {
    /// Empty bounding box (identity element for [`Self::grow_point`] and [`Self::grow_aabb`]).
    #[inline]
    pub fn empty() -> Self {
        Self {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
        }
    }

    /// Expands this box to include point `p`.
    #[inline]
    pub fn grow_point(&mut self, p: [f32; 3]) {
        for i in 0..3 {
            self.min[i] = self.min[i].min(p[i]);
            self.max[i] = self.max[i].max(p[i]);
        }
    }

    /// Expands this box to include `other`.
    #[inline]
    pub fn grow_aabb(&mut self, other: Aabb) {
        for i in 0..3 {
            self.min[i] = self.min[i].min(other.min[i]);
            self.max[i] = self.max[i].max(other.max[i]);
        }
    }

    /// Center of the bounding box.
    #[inline]
    pub fn centroid(&self) -> [f32; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    /// Surface area `2 * (dx*dy + dy*dz + dz*dx)`, or `0.0` if empty.
    #[inline]
    pub fn surface_area(&self) -> f32 {
        let dx = self.max[0] - self.min[0];
        let dy = self.max[1] - self.min[1];
        let dz = self.max[2] - self.min[2];
        if dx < 0.0 || dy < 0.0 || dz < 0.0 {
            return 0.0;
        }
        2.0 * (dx * dy + dy * dz + dz * dx)
    }

    /// Slab-method ray-AABB intersection in `[t_min, t_max]`.
    ///
    /// Returns `Some(t_enter)` on hit, or `None` on miss (or if empty).
    #[inline]
    pub fn intersect_ray(
        &self,
        orig: [f32; 3],
        inv_dir: [f32; 3],
        t_min: f32,
        t_max: f32,
    ) -> Option<f32> {
        if self.min[0] > self.max[0] || self.min[1] > self.max[1] || self.min[2] > self.max[2] {
            return None;
        }
        let mut t_enter = t_min;
        let mut t_exit = t_max;
        for i in 0..3 {
            if !inv_dir[i].is_finite() {
                if orig[i] < self.min[i] || orig[i] > self.max[i] {
                    return None;
                }
                continue;
            }
            let t0 = (self.min[i] - orig[i]) * inv_dir[i];
            let t1 = (self.max[i] - orig[i]) * inv_dir[i];
            let lo = t0.min(t1);
            let hi = t0.max(t1);
            t_enter = t_enter.max(lo);
            t_exit = t_exit.min(hi);
        }
        if t_enter <= t_exit {
            Some(t_enter)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_box_has_zero_area_and_misses_rays() {
        let b = Aabb::empty();
        assert_eq!(b.surface_area(), 0.0);
        let hit = b.intersect_ray([0.0, 0.0, 0.0], safe_inv_dir([1.0, 0.0, 0.0]), 0.0, 100.0);
        assert!(hit.is_none());
    }

    #[test]
    fn grow_and_metrics() {
        let mut a = Aabb::empty();
        a.grow_point([1.0, 2.0, 3.0]);
        a.grow_point([3.0, 6.0, 9.0]);
        assert_eq!(a.centroid(), [2.0, 4.0, 6.0]);
        // dx=2, dy=4, dz=6 -> 2*(8 + 24 + 12) = 88
        assert!((a.surface_area() - 88.0).abs() < 1e-5);

        let mut b = Aabb::empty();
        b.grow_point([-1.0, 0.0, 0.0]);
        a.grow_aabb(b);
        assert_eq!(a.min, [-1.0, 0.0, 0.0]);
        assert_eq!(a.max, [3.0, 6.0, 9.0]);
    }

    #[test]
    fn slab_hit_miss_and_axis_aligned_grazing() {
        let b = Aabb {
            min: [0.0, 0.0, 0.0],
            max: [2.0, 2.0, 2.0],
        };
        // Direct hit along +X
        let t = b.intersect_ray([-3.0, 1.0, 1.0], safe_inv_dir([1.0, 0.0, 0.0]), 0.0, 10.0);
        assert!((t.unwrap() - 3.0).abs() < 1e-5);

        // Ray lying on boundary y = 0 with raw infinite inv_dir
        let raw_inv = [1.0, f32::INFINITY, f32::INFINITY];
        let t_edge = b.intersect_ray([-3.0, 0.0, 1.0], raw_inv, 0.0, 10.0);
        assert!((t_edge.unwrap() - 3.0).abs() < 1e-5);

        // Miss parallel outside
        assert!(
            b.intersect_ray([-3.0, 3.0, 1.0], safe_inv_dir([1.0, 0.0, 0.0]), 0.0, 10.0)
                .is_none()
        );
        // Miss behind ray
        assert!(
            b.intersect_ray([5.0, 1.0, 1.0], safe_inv_dir([1.0, 0.0, 0.0]), 0.0, 10.0)
                .is_none()
        );
    }
}

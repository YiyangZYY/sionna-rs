//! SAH-binned BVH and ray-triangle intersection engine for `sionna.rt`.

pub mod aabb;
#[allow(clippy::module_inception)]
pub mod bvh;
pub mod ops;

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "python")]
pub mod python;

pub use aabb::{Aabb, safe_inv_dir};
pub use bvh::{
    Bvh, BvhView, ClosestHit, intersect_triangle, trace_closest_ray, trace_closest_ray_view,
    trace_occluded_ray, trace_occluded_ray_view,
};

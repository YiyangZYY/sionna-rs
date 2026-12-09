//! Ray-tracing path solvers: Shoot-and-Bounce + Image Method.
//!
//! Follows `sionna/rt/path_solvers/{sb_candidate_generator.py,image_method.py}`
//! in Sionna RT 2.2.1.

pub mod image_method;
pub mod sb;

#[cfg(feature = "python")]
pub mod python;

pub use image_method::{
    CandidateInteraction, INTERACTION_DIFFUSE, INTERACTION_NONE, INTERACTION_REFRACTION,
    INTERACTION_SPECULAR, ValidatedPath, refine_specular_chain,
};
pub use sb::{TraceConfig, TracedPaths, fibonacci_sphere, trace_paths_cpu};

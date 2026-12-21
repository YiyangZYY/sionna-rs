//! Shoot-and-Bounce (SB) candidate discovery + Image Method refinement on the Rust BVH.
//!
//! Follows `SBCandidateGenerator` and `PathSolver` in Sionna RT 2.2.1
//! (`sionna/rt/path_solvers/sb_candidate_generator.py`), parallelized across
//! rays and `(rx, tx)` pairs with `rayon`.

use std::collections::HashSet;

use rayon::prelude::*;

use super::image_method::{
    CandidateInteraction, INTERACTION_DIFFUSE, INTERACTION_NONE, INTERACTION_REFRACTION,
    INTERACTION_SPECULAR, ValidatedPath, add3, dot3, norm3, refine_specular_chain, scale3, sub3,
};
use crate::rt::bvh::{BvhView, trace_closest_ray_view, trace_occluded_ray_view};

const RAY_EPS: f32 = 1.0e-3;
const T_MAX: f32 = 1.0e9;

type ChainWithKeys = (Vec<PlaneKey>, Vec<CandidateInteraction>);
type ChunkCandidateOut = (Vec<ChainWithKeys>, Vec<ValidatedPath>);
type BounceFrame = ([f32; 3], [f32; 3], Vec<CandidateInteraction>, Vec<PlaneKey>);

/// Quantized plane key for deduplicating candidate interaction sequences.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PlaneKey {
    obj_id: i32,
    interaction_type: i32,
    nx: i32,
    ny: i32,
    nz: i32,
    d: i32,
}

impl PlaneKey {
    fn from_candidate(c: &CandidateInteraction) -> Self {
        // Canonicalize normal sign so opposite normals of the same plane share a key.
        let mut n = c.normal;
        let flip = n[0] < -1e-4
            || (n[0].abs() <= 1e-4 && n[1] < -1e-4)
            || (n[0].abs() <= 1e-4 && n[1].abs() <= 1e-4 && n[2] < 0.0);
        if flip {
            n = [-n[0], -n[1], -n[2]];
        }
        let d = dot3(c.point, n);
        Self {
            obj_id: c.obj_id,
            interaction_type: c.interaction_type,
            nx: (n[0] * 1000.0).round() as i32,
            ny: (n[1] * 1000.0).round() as i32,
            nz: (n[2] * 1000.0).round() as i32,
            d: (d * 100.0).round() as i32,
        }
    }
}

/// Quantized vertex key for deduplicating validated paths.
fn path_vertex_key(path: &ValidatedPath) -> Vec<(i32, i32, i32, i32)> {
    path.vertices
        .iter()
        .zip(&path.interactions)
        .map(|(v, &ity)| {
            (
                ity,
                (v[0] * 100.0).round() as i32,
                (v[1] * 100.0).round() as i32,
                (v[2] * 100.0).round() as i32,
            )
        })
        .collect()
}

/// Generates `n` nearly uniform unit directions on the unit sphere via the Fibonacci lattice.
pub fn fibonacci_sphere(n: usize) -> Vec<[f32; 3]> {
    if n == 0 {
        return Vec::new();
    }
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let n_f = n as f64;
    (0..n)
        .map(|i| {
            let y = 1.0 - (2.0 * (i as f64 + 0.5)) / n_f;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden_angle * (i as f64);
            [(r * theta.cos()) as f32, y as f32, (r * theta.sin()) as f32]
        })
        .collect()
}

/// Configuration for `trace_paths_cpu`.
#[derive(Clone, Copy, Debug)]
pub struct TraceConfig {
    pub max_depth: usize,
    pub num_samples: usize,
    pub max_paths_per_pair: usize,
    pub los: bool,
    pub specular_reflection: bool,
    pub diffuse_reflection: bool,
    pub refraction: bool,
}

/// Flat packed path tensors for all `(num_rx, num_tx)` pairs.
#[derive(Clone, Debug)]
pub struct TracedPaths {
    pub num_rx: usize,
    pub num_tx: usize,
    pub max_depth: usize,
    pub max_paths: usize,
    /// `[num_rx, num_tx, max_depth, max_paths, 3]`
    pub vertices: Vec<f32>,
    /// `[num_rx, num_tx, max_depth, max_paths, 3]`
    pub normals: Vec<f32>,
    /// `[num_rx, num_tx, max_depth, max_paths]` (`-1` for unused slots)
    pub objects: Vec<i32>,
    /// `[num_rx, num_tx, max_depth, max_paths]` (`0` = NONE)
    pub interactions: Vec<i32>,
    /// `[num_rx, num_tx, max_paths]` (`1` = valid, `0` = invalid)
    pub valid: Vec<u8>,
}

/// Traces LoS, specular reflection, refraction, and optional diffuse paths for all `(tx, rx)` pairs.
pub fn trace_paths_cpu(
    bvh: BvhView<'_>,
    tx_pos: &[[f32; 3]],
    rx_pos: &[[f32; 3]],
    cfg: TraceConfig,
) -> TracedPaths {
    let num_tx = tx_pos.len();
    let num_rx = rx_pos.len();
    let dirs = if cfg.max_depth > 0
        && (cfg.specular_reflection || cfg.refraction || cfg.diffuse_reflection)
    {
        fibonacci_sphere(cfg.num_samples)
    } else {
        Vec::new()
    };

    // Per-TX candidate discovery: shoot Fibonacci rays and collect unique plane chains
    // (plus optional diffuse hit points) in parallel across TXs and ray chunks.
    let per_tx_candidates: Vec<(Vec<Vec<CandidateInteraction>>, Vec<ValidatedPath>)> = tx_pos
        .par_iter()
        .map(|&tx| {
            if dirs.is_empty() || bvh.num_tris == 0 {
                return (Vec::new(), Vec::new());
            }

            // Shoot rays in parallel and collect per-chunk candidate chains.
            let chunk_size = (dirs.len() / 32).max(256);
            let chunk_results: Vec<ChunkCandidateOut> = dirs
                .par_chunks(chunk_size)
                .map(|chunk| {
                    let mut local_seen: HashSet<Vec<PlaneKey>> = HashSet::new();
                    let mut local_chains = Vec::new();
                    let mut local_diffuse = Vec::new();

                    for &d0 in chunk {
                        // Branching DFS over specular reflection and refraction up to max_depth.
                        // Stack entries: (origin, dir, chain, keys)
                        let mut stack: Vec<BounceFrame> = Vec::with_capacity(cfg.max_depth + 1);
                        stack.push((tx, d0, Vec::new(), Vec::new()));

                        while let Some((orig, dir, chain, keys)) = stack.pop() {
                            if chain.len() >= cfg.max_depth {
                                continue;
                            }
                            let hit = trace_closest_ray_view(&bvh, orig, dir, RAY_EPS, T_MAX);
                            if !hit.is_hit() {
                                continue;
                            }
                            let hit_pt = add3(orig, scale3(dir, hit.t));
                            let mut n = hit.normal;
                            if dot3(n, dir) > 0.0 {
                                n = scale3(n, -1.0);
                            }

                            // 1. Specular reflection branch
                            if cfg.specular_reflection {
                                let cand = CandidateInteraction {
                                    point: hit_pt,
                                    normal: n,
                                    obj_id: hit.obj_id,
                                    interaction_type: INTERACTION_SPECULAR,
                                };
                                let key = PlaneKey::from_candidate(&cand);
                                let mut next_chain = chain.clone();
                                next_chain.push(cand);
                                let mut next_keys = keys.clone();
                                next_keys.push(key);

                                if local_seen.insert(next_keys.clone()) {
                                    local_chains.push((next_keys.clone(), next_chain.clone()));
                                }
                                if next_chain.len() < cfg.max_depth {
                                    let refl_dir = sub3(dir, scale3(n, 2.0 * dot3(dir, n)));
                                    stack.push((hit_pt, refl_dir, next_chain, next_keys));
                                }
                            }

                            // 2. Refraction (transmission) branch
                            if cfg.refraction {
                                let cand = CandidateInteraction {
                                    point: hit_pt,
                                    normal: n,
                                    obj_id: hit.obj_id,
                                    interaction_type: INTERACTION_REFRACTION,
                                };
                                let key = PlaneKey::from_candidate(&cand);
                                let mut next_chain = chain.clone();
                                next_chain.push(cand);
                                let mut next_keys = keys.clone();
                                next_keys.push(key);

                                if local_seen.insert(next_keys.clone()) {
                                    local_chains.push((next_keys.clone(), next_chain.clone()));
                                }
                                if next_chain.len() < cfg.max_depth {
                                    stack.push((hit_pt, dir, next_chain, next_keys));
                                }
                            }

                            // 3. Diffuse scattering candidate (single-bounce / last-bounce)
                            if cfg.diffuse_reflection
                                && chain.is_empty()
                                && local_diffuse.len() < 64
                            {
                                local_diffuse.push(ValidatedPath {
                                    vertices: vec![hit_pt],
                                    normals: vec![n],
                                    obj_ids: vec![hit.obj_id],
                                    interactions: vec![INTERACTION_DIFFUSE],
                                });
                            }
                        }
                    }
                    (local_chains, local_diffuse)
                })
                .collect();

            let mut global_seen: HashSet<Vec<PlaneKey>> = HashSet::new();
            let mut unique_chains = Vec::new();
            let mut diffuse_cands = Vec::new();
            for (chains, diffs) in chunk_results {
                for (keys, chain) in chains {
                    if global_seen.insert(keys) {
                        unique_chains.push(chain);
                    }
                }
                if diffuse_cands.len() < 128 {
                    diffuse_cands.extend(diffs);
                }
            }
            (unique_chains, diffuse_cands)
        })
        .collect();

    // Refine all candidate chains for every (rx, tx) pair in parallel.
    let pairs: Vec<(usize, usize)> = (0..num_rx)
        .flat_map(|r| (0..num_tx).map(move |t| (r, t)))
        .collect();

    let pair_paths: Vec<Vec<ValidatedPath>> = pairs
        .par_iter()
        .map(|&(r, t)| {
            let tx = tx_pos[t];
            let rx = rx_pos[r];
            let mut paths = Vec::new();

            // LoS check
            if cfg.los {
                let diff = sub3(rx, tx);
                let dist = norm3(diff);
                let unoccluded = if dist <= 2.0 * RAY_EPS || bvh.num_tris == 0 {
                    true
                } else {
                    let dir = scale3(diff, 1.0 / dist);
                    !trace_occluded_ray_view(&bvh, tx, dir, RAY_EPS, dist - RAY_EPS)
                };
                if unoccluded {
                    paths.push(ValidatedPath {
                        vertices: Vec::new(),
                        normals: Vec::new(),
                        obj_ids: Vec::new(),
                        interactions: Vec::new(),
                    });
                }
            }

            // Refine specular / refraction chains via Image Method
            let (ref chains, ref diff_cands) = per_tx_candidates[t];
            let mut seen_verts: HashSet<Vec<(i32, i32, i32, i32)>> = HashSet::new();
            for chain in chains {
                if paths.len() >= cfg.max_paths_per_pair {
                    break;
                }
                if let Some(vp) = refine_specular_chain(bvh, tx, rx, chain) {
                    let vkey = path_vertex_key(&vp);
                    if seen_verts.insert(vkey) {
                        paths.push(vp);
                    }
                }
            }

            // Validate diffuse candidates (visible to rx on same side of normal)
            if cfg.diffuse_reflection {
                for cand in diff_cands {
                    if paths.len() >= cfg.max_paths_per_pair {
                        break;
                    }
                    let pt = cand.vertices[0];
                    let n = cand.normals[0];
                    let diff = sub3(rx, pt);
                    let dist = norm3(diff);
                    if dist <= 2.0 * RAY_EPS || dot3(diff, n) <= 0.0 {
                        continue;
                    }
                    let dir = scale3(diff, 1.0 / dist);
                    if !trace_occluded_ray_view(&bvh, pt, dir, RAY_EPS, dist - RAY_EPS) {
                        paths.push(cand.clone());
                    }
                }
            }

            paths
        })
        .collect();

    let max_paths = pair_paths.iter().map(Vec::len).max().unwrap_or(0);
    let max_depth = cfg.max_depth;

    let total_slots = num_rx * num_tx * max_depth * max_paths;
    let mut vertices = vec![0.0f32; total_slots * 3];
    let mut normals = vec![0.0f32; total_slots * 3];
    let mut objects = vec![-1i32; total_slots];
    let mut interactions = vec![INTERACTION_NONE; total_slots];
    let mut valid = vec![0u8; num_rx * num_tx * max_paths];

    for (pair_idx, paths) in pair_paths.iter().enumerate() {
        let r = pair_idx / num_tx;
        let t = pair_idx % num_tx;
        for (p_idx, path) in paths.iter().enumerate() {
            valid[(r * num_tx + t) * max_paths + p_idx] = 1;
            for d in 0..path.vertices.len().min(max_depth) {
                let slot = (((r * num_tx + t) * max_depth + d) * max_paths) + p_idx;
                vertices[slot * 3] = path.vertices[d][0];
                vertices[slot * 3 + 1] = path.vertices[d][1];
                vertices[slot * 3 + 2] = path.vertices[d][2];
                normals[slot * 3] = path.normals[d][0];
                normals[slot * 3 + 1] = path.normals[d][1];
                normals[slot * 3 + 2] = path.normals[d][2];
                objects[slot] = path.obj_ids[d];
                interactions[slot] = path.interactions[d];
            }
        }
    }

    TracedPaths {
        num_rx,
        num_tx,
        max_depth,
        max_paths,
        vertices,
        normals,
        objects,
        interactions,
        valid,
    }
}

/// Refines specular candidate triangle chains traced on GPU (`gpu_tris: [num_tx, num_rays, max_depth]`)
/// via exact Image Method + LoS occlusion check on CPU.
pub fn refine_gpu_sb_chains(
    bvh: BvhView<'_>,
    tx_pos: &[[f32; 3]],
    rx_pos: &[[f32; 3]],
    gpu_tris: &[i32],
    num_rays: usize,
    cfg: TraceConfig,
) -> TracedPaths {
    let num_tx = tx_pos.len();
    let num_rx = rx_pos.len();
    let max_depth = cfg.max_depth;

    // 1. Deduplicate unique plane-key chains per TX in parallel from GPU-traced triangle indices.
    let per_tx_chains: Vec<Vec<Vec<CandidateInteraction>>> = (0..num_tx)
        .into_par_iter()
        .map(|t| {
            let mut seen: HashSet<Vec<PlaneKey>> = HashSet::new();
            let mut chains: Vec<Vec<CandidateInteraction>> = Vec::new();
            if bvh.num_tris == 0 || max_depth == 0 {
                return chains;
            }
            let tx_slice = &gpu_tris[t * num_rays * max_depth..(t + 1) * num_rays * max_depth];

            // Parallel chunk scan to collect local unique triangle-index prefixes first.
            let local_sets: Vec<HashSet<Vec<i32>>> = tx_slice
                .par_chunks(16_384 * max_depth)
                .map(|chunk| {
                    let mut loc: HashSet<Vec<i32>> = HashSet::new();
                    let n_c = chunk.len() / max_depth;
                    for r in 0..n_c {
                        let base = r * max_depth;
                        let mut pref = Vec::with_capacity(max_depth);
                        for d in 0..max_depth {
                            let tri = chunk[base + d];
                            if tri < 0 || (tri as usize) >= bvh.num_tris {
                                break;
                            }
                            pref.push(tri);
                            loc.insert(pref.clone());
                        }
                    }
                    loc
                })
                .collect();

            let mut unique_tri_chains: HashSet<Vec<i32>> = HashSet::new();
            for s in local_sets {
                unique_tri_chains.extend(s);
            }

            for tri_chain in unique_tri_chains {
                let mut cands = Vec::with_capacity(tri_chain.len());
                let mut keys = Vec::with_capacity(tri_chain.len());
                for &tri in &tri_chain {
                    let ti = tri as usize;
                    let v0 = [
                        bvh.tri_v0[3 * ti],
                        bvh.tri_v0[3 * ti + 1],
                        bvh.tri_v0[3 * ti + 2],
                    ];
                    let e1 = [
                        bvh.tri_e1[3 * ti],
                        bvh.tri_e1[3 * ti + 1],
                        bvh.tri_e1[3 * ti + 2],
                    ];
                    let e2 = [
                        bvh.tri_e2[3 * ti],
                        bvh.tri_e2[3 * ti + 1],
                        bvh.tri_e2[3 * ti + 2],
                    ];
                    let nx = e1[1] * e2[2] - e1[2] * e2[1];
                    let ny = e1[2] * e2[0] - e1[0] * e2[2];
                    let nz = e1[0] * e2[1] - e1[1] * e2[0];
                    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-12);
                    let normal = [nx / len, ny / len, nz / len];
                    let obj_id = bvh.tri_ids[2 * ti];
                    let c = CandidateInteraction {
                        point: v0,
                        normal,
                        obj_id,
                        interaction_type: INTERACTION_SPECULAR,
                    };
                    keys.push(PlaneKey::from_candidate(&c));
                    cands.push(c);
                }
                if seen.insert(keys) {
                    chains.push(cands);
                }
            }
            chains
        })
        .collect();

    // 2. Refine every unique chain via exact Image Method for each (rx, tx) pair.
    let pair_paths: Vec<Vec<ValidatedPath>> = (0..num_rx * num_tx)
        .into_par_iter()
        .map(|pair_idx| {
            let r = pair_idx / num_tx;
            let t = pair_idx % num_tx;
            let tx = tx_pos[t];
            let rx = rx_pos[r];
            let mut paths: Vec<ValidatedPath> = Vec::new();
            let mut seen_verts: HashSet<Vec<(i32, i32, i32, i32)>> = HashSet::new();

            if cfg.los {
                let diff = sub3(rx, tx);
                let dist = norm3(diff);
                if dist > 2.0 * RAY_EPS {
                    let dir = scale3(diff, 1.0 / dist);
                    if !trace_occluded_ray_view(&bvh, tx, dir, RAY_EPS, dist - RAY_EPS) {
                        paths.push(ValidatedPath {
                            vertices: Vec::new(),
                            normals: Vec::new(),
                            obj_ids: Vec::new(),
                            interactions: Vec::new(),
                        });
                    }
                }
            }

            for chain in &per_tx_chains[t] {
                if paths.len() >= cfg.max_paths_per_pair {
                    break;
                }
                if let Some(vp) = refine_specular_chain(bvh, tx, rx, chain) {
                    let vkey = path_vertex_key(&vp);
                    if seen_verts.insert(vkey) {
                        paths.push(vp);
                    }
                }
            }
            paths
        })
        .collect();

    let max_paths = pair_paths.iter().map(Vec::len).max().unwrap_or(0);
    let total_slots = num_rx * num_tx * max_depth * max_paths;
    let mut vertices = vec![0.0f32; total_slots * 3];
    let mut normals = vec![0.0f32; total_slots * 3];
    let mut objects = vec![-1i32; total_slots];
    let mut interactions = vec![INTERACTION_NONE; total_slots];
    let mut valid = vec![0u8; num_rx * num_tx * max_paths];

    for (pair_idx, paths) in pair_paths.iter().enumerate() {
        let r = pair_idx / num_tx;
        let t = pair_idx % num_tx;
        for (p_idx, path) in paths.iter().enumerate() {
            valid[(r * num_tx + t) * max_paths + p_idx] = 1;
            for d in 0..path.vertices.len().min(max_depth) {
                let slot = (((r * num_tx + t) * max_depth + d) * max_paths) + p_idx;
                vertices[slot * 3] = path.vertices[d][0];
                vertices[slot * 3 + 1] = path.vertices[d][1];
                vertices[slot * 3 + 2] = path.vertices[d][2];
                normals[slot * 3] = path.normals[d][0];
                normals[slot * 3 + 1] = path.normals[d][1];
                normals[slot * 3 + 2] = path.normals[d][2];
                objects[slot] = path.obj_ids[d];
                interactions[slot] = path.interactions[d];
            }
        }
    }

    TracedPaths {
        num_rx,
        num_tx,
        max_depth,
        max_paths,
        vertices,
        normals,
        objects,
        interactions,
        valid,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rt::bvh::Bvh;

    #[test]
    fn simple_reflector_finds_los_and_specular() {
        let verts = [
            [-50.0, -50.0, 0.0],
            [50.0, -50.0, 0.0],
            [50.0, 50.0, 0.0],
            [-50.0, 50.0, 0.0],
        ];
        let faces = [[0, 1, 2], [0, 2, 3]];
        let obj_ids = [0, 0];
        let bvh = Bvh::build(&verts, &faces, &obj_ids);

        let out = trace_paths_cpu(
            bvh.view(),
            &[[-5.0, 0.0, 2.0]],
            &[[5.0, 0.0, 2.0]],
            TraceConfig {
                max_depth: 2,
                num_samples: 1024,
                max_paths_per_pair: 64,
                los: true,
                specular_reflection: true,
                diffuse_reflection: false,
                refraction: false,
            },
        );
        assert_eq!(out.max_paths, 2);
        assert_eq!(out.valid, vec![1, 1]);
        // Path 0: LoS (interaction == 0), Path 1: Specular reflection at (0, 0, 0).
        assert_eq!(out.interactions[0], INTERACTION_NONE);
        assert_eq!(out.interactions[1], INTERACTION_SPECULAR);
        assert!(out.vertices[3].abs() < 1e-3);
        assert!(out.vertices[4].abs() < 1e-3);
        assert!(out.vertices[5].abs() < 1e-3);
    }
}

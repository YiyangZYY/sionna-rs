//! Successive-cancellation list (SCL) decoding of a polar code: the reference
//! version, written to be read next to the algorithm.
//!
//! Follows `PolarSCLDecoder` in Sionna 2.2.1's `sionna/phy/fec/polar/decoding.py`:
//! LLR-based SCL (Balatsoukas-Stimming et al., "LLR-based successive
//! cancellation list decoding of polar codes", 2015) with the Fast-SCL
//! shortcuts of Hashemi et al. ("Fast and flexible successive-cancellation list
//! decoders for polar codes", 2017), including where it clips.
//!
//! The tree walk is SC's (`sc.rs`), run for a list of paths at once. Where SC
//! decides a bit, each path splits into two candidates, one per decision, and
//! the `list_size` candidates with the smallest path metric survive. The metric
//! of a path is the sum, over the decisions it made, of
//!
//! ```text
//!     softplus(-(1 - 2 u) a)  =  ln(1 + e^(-(1 - 2 u) a))
//! ```
//!
//! for decision u on a node of LLR a: about |a| for a decision against the LLR,
//! about 0 for one with it. Three kinds of subtree are decided whole, without
//! walking them (Fast-SCL):
//! - rate 0 (all frozen): every bit is 0, no split;
//! - repetition (all frozen but the last): the codeword is all 0s or all 1s,
//!   one split;
//! - rate 1 (none frozen): the hard decision on each LLR, and as the second
//!   candidate the same with its least reliable bit flipped, one split.
//!
//! Notable rules:
//! - inputs are logits ln(Pr(1) / Pr(0)), as everywhere in sionna-rs; inside,
//!   LLRs ln(Pr(0) / Pr(1)), as in the literature. The channel LLRs and the
//!   inputs of `f` are clipped to +-llr_max (30 in Sionna); `g` does not clip.
//! - candidates are numbered as in Sionna, every path's 0-decision first, then
//!   every path's 1-decision; equal metrics keep the lower number.
//! - the list starts with one live path and `list_size - 1` dead ones (metric
//!   +inf), which the first splits replace.

use super::boxplus::{boxplus_min, softplus};

/// Decodes one codeword into `list_size` candidates, best first.
///
/// - `llr_ch`: `[n]` channel logits, n a power of two of at least 2;
/// - `frozen`: `[n]` whether each bit of u is frozen (to 0);
/// - `u_hat`: `[list_size, n]` each candidate's bits of u;
/// - `pm`: `[list_size]` each candidate's path metric, in increasing order.
pub fn decode(
    llr_ch: &[f64],
    frozen: &[bool],
    list_size: usize,
    llr_max: f64,
    u_hat: &mut [u8],
    pm: &mut [f64],
) {
    let n = llr_ch.len();
    assert!(n.is_power_of_two() && n >= 2 && frozen.len() == n && list_size >= 1);
    assert!(u_hat.len() == list_size * n && pm.len() == list_size);
    let root: Vec<f64> = llr_ch
        .iter()
        .map(|&l| (-l).clamp(-llr_max, llr_max))
        .collect();
    let mut list = List::new(&root, list_size);
    let num_stages = n.trailing_zeros() as usize;
    walk(&mut list, frozen, llr_max, num_stages, 0);

    let mut order: Vec<usize> = (0..list_size).collect();
    order.sort_by(|&a, &b| list.paths[a].pm.total_cmp(&list.paths[b].pm));
    for ((&p, u), metric) in order.iter().zip(u_hat.chunks_mut(n)).zip(pm.iter_mut()) {
        u.copy_from_slice(&list.paths[p].u);
        *metric = list.paths[p].pm;
    }
}

// ---------------------------------------------------------------------------
// A path and the list

/// One path's decoder state.
///
/// A node of length 2^s at offset `off` keeps its LLRs in its stage's slot of
/// `alpha`, and its re-encoded bits in one half of its stage's slot of `beta`
/// (the half bit s of `off` names: left children in the first, right children
/// in the second), so that its parent finds both children's bits.
#[derive(Clone)]
struct Path {
    alpha: Vec<f64>, // [2n - 1], stage s at 2^s - 1; stage log2(n), the channel, is the same in every path
    beta: Vec<u8>,   // [3n - 2], stage s at 2^(s + 1) - 2, 2^(s + 1) long
    u: Vec<u8>,      // [n], the decided bits of u
    pm: f64,         // the path metric
}

impl Path {
    fn alpha(&self, stage: usize) -> &[f64] {
        &self.alpha[(1 << stage) - 1..][..1 << stage]
    }

    fn beta_mut(&mut self, stage: usize, off: usize) -> &mut [u8] {
        let m = 1 << stage;
        &mut self.beta[2 * m - 2 + (off & m)..][..m]
    }

    /// Becomes a copy of `other`. The channel's slot, the same in every path,
    /// is left alone.
    fn copy_from(&mut self, other: &Path) {
        let n = self.u.len();
        self.alpha[..n - 1].copy_from_slice(&other.alpha[..n - 1]);
        self.beta.copy_from_slice(&other.beta);
        self.u.copy_from_slice(&other.u);
        self.pm = other.pm;
    }
}

struct List {
    paths: Vec<Path>,
    spare: Vec<Path>, // where a split writes the survivors, then swapped in
}

impl List {
    fn new(root: &[f64], list_size: usize) -> Self {
        let n = root.len();
        let mut path = Path {
            alpha: vec![0.0; 2 * n - 1],
            beta: vec![0; 3 * n - 2],
            u: vec![0; n],
            pm: f64::INFINITY,
        };
        path.alpha[n - 1..].copy_from_slice(root);
        let mut paths = vec![path; list_size];
        paths[0].pm = 0.0;
        Self {
            spare: paths.clone(),
            paths,
        }
    }

    /// Splits every path in two, by the metrics `pm[p] = [0-decision,
    /// 1-decision]`, and keeps the best `list_size` candidates. `decide` writes a
    /// survivor's decision into it: `(path, its parent's index, the decision)`.
    fn split(&mut self, pm: &[[f64; 2]], mut decide: impl FnMut(&mut Path, usize, usize)) {
        let list_size = self.paths.len();
        let metric = |c: usize| pm[c % list_size][c / list_size];
        let mut candidates: Vec<usize> = (0..2 * list_size).collect();
        candidates.sort_by(|&a, &b| metric(a).total_cmp(&metric(b))); // stable
        for (survivor, &c) in self.spare.iter_mut().zip(&candidates) {
            let (parent, decision) = (c % list_size, c / list_size);
            survivor.copy_from(&self.paths[parent]);
            survivor.pm = metric(c);
            decide(survivor, parent, decision);
        }
        std::mem::swap(&mut self.paths, &mut self.spare);
    }
}

// ---------------------------------------------------------------------------
// The tree walk

/// Decodes the subtree of length 2^stage at offset `off`, for every path.
fn walk(list: &mut List, frozen: &[bool], llr_max: f64, stage: usize, off: usize) {
    let m = 1 << stage;
    let node = &frozen[off..off + m];
    let num_frozen = node.iter().filter(|&&f| f).count();
    if num_frozen == m {
        rate_0(list, stage, off);
    } else if m == 1 || num_frozen == m - 1 && !node[m - 1] {
        repetition(list, stage, off); // a leaf that is not frozen is one too
    } else if num_frozen == 0 {
        rate_1(list, stage, off);
    } else {
        let half = m / 2;
        for path in &mut list.paths {
            let (child, parent) = path.alpha.split_at_mut(m - 1);
            let (a, child) = (&parent[..m], &mut child[half - 1..]);
            for i in 0..half {
                child[i] = boxplus_min(a[i], a[i + half], llr_max);
            }
        }
        walk(list, frozen, llr_max, stage - 1, off);

        for path in &mut list.paths {
            let (child, parent) = path.alpha.split_at_mut(m - 1);
            let (a, child) = (&parent[..m], &mut child[half - 1..]);
            let beta_left = &path.beta[m - 2..][..half];
            for i in 0..half {
                child[i] = (1.0 - 2.0 * f64::from(beta_left[i])) * a[i] + a[i + half];
            }
        }
        walk(list, frozen, llr_max, stage - 1, off + half);

        for path in &mut list.paths {
            let (children, parent) = path.beta.split_at_mut(2 * m - 2);
            let (left, right) = children[m - 2..].split_at(half);
            let beta = &mut parent[off & m..][..m];
            for i in 0..half {
                (beta[i], beta[half + i]) = (left[i] ^ right[i], right[i]);
            }
        }
    }
}

/// All frozen: every bit is 0, each costing `softplus(-a)`.
fn rate_0(list: &mut List, stage: usize, off: usize) {
    let m = 1 << stage;
    for path in &mut list.paths {
        path.pm += path.alpha(stage).iter().map(|&a| softplus(-a)).sum::<f64>();
        path.beta_mut(stage, off).fill(0);
        path.u[off..off + m].fill(0);
    }
}

/// All frozen but the last bit: the codeword is all `d`s, for decision d.
fn repetition(list: &mut List, stage: usize, off: usize) {
    let m = 1 << stage;
    let pm: Vec<[f64; 2]> = list
        .paths
        .iter()
        .map(|path| {
            let a = path.alpha(stage);
            [
                path.pm + a.iter().map(|&a| softplus(-a)).sum::<f64>(),
                path.pm + a.iter().map(|&a| softplus(a)).sum::<f64>(),
            ]
        })
        .collect();
    list.split(&pm, |path, _, d| {
        path.beta_mut(stage, off).fill(d as u8);
        path.u[off..off + m].fill(0);
        path.u[off + m - 1] = d as u8;
    });
}

/// None frozen: the hard decision on every LLR, or the same with the least
/// reliable bit flipped at the cost of its |a|.
fn rate_1(list: &mut List, stage: usize, off: usize) {
    let m = 1 << stage;
    let mut hard = Vec::with_capacity(list.paths.len()); // [path][m]
    let mut weakest = Vec::with_capacity(list.paths.len());
    let pm: Vec<[f64; 2]> = list
        .paths
        .iter()
        .map(|path| {
            let a = path.alpha(stage);
            hard.push(a.iter().map(|&a| u8::from(a < 0.0)).collect::<Vec<_>>());
            let mut j = 0;
            for (i, &x) in a.iter().enumerate() {
                if x.abs() < a[j].abs() {
                    j = i;
                }
            }
            weakest.push(j);
            let sure = a.iter().map(|&a| softplus(-a.abs())).sum::<f64>();
            [path.pm + sure, path.pm + (sure + a[j].abs())]
        })
        .collect();
    list.split(&pm, |path, parent, d| {
        let beta = path.beta_mut(stage, off);
        beta.copy_from_slice(&hard[parent]);
        beta[weakest[parent]] ^= d as u8;
        // The node's u from its codeword: the polar transform is its own inverse.
        let u = &mut path.u[off..off + m];
        u.copy_from_slice(&path.beta[2 * m - 2 + (off & m)..][..m]);
        polar_transform(u);
    });
}

/// x = u F^(kron log2 m), F = [[1, 0], [1, 1]], in place; its own inverse.
fn polar_transform(x: &mut [u8]) {
    let mut stride = 1;
    while stride < x.len() {
        for block in x.chunks_mut(2 * stride) {
            let (left, right) = block.split_at_mut(stride);
            for (l, r) in left.iter_mut().zip(right.iter()) {
                *l ^= r;
            }
        }
        stride *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::super::sc::{self, tests::*};
    use super::*;

    fn run(llr: &[f64], frozen: &[bool], list_size: usize) -> (Vec<u8>, Vec<f64>) {
        let n = llr.len();
        let (mut u, mut pm) = (vec![9; list_size * n], vec![0.0; list_size]);
        decode(llr, frozen, list_size, 30.0, &mut u, &mut pm);
        (u, pm)
    }

    #[test]
    fn decodes_a_clean_codeword() {
        let frozen = frozen16();
        for list_size in [1, 2, 8] {
            for seed in 0..8 {
                let u = info_bits(&frozen, seed);
                let (u_hat, pm) = run(&logits(&u, 4.0), &frozen, list_size);
                assert_eq!(u_hat[..16], u[..], "L={list_size}");
                assert!(pm.windows(2).all(|w| w[0] <= w[1]));
            }
        }
    }

    #[test]
    fn a_list_of_one_is_sc() {
        // On a code with every kind of node, the shortcuts decide as SC would.
        let frozen = frozen16();
        for seed in 0..20 {
            let u = info_bits(&frozen, seed);
            let noise = logits(&info_bits(&[false; 16], seed + 100), 1.3);
            // Uneven sizes, so that no LLR cancels to exactly 0, where SC and the
            // rate-1 shortcut break the tie differently (as in Sionna).
            let llr: Vec<f64> = (logits(&u, 1.0).iter().zip(&noise).enumerate())
                .map(|(i, (a, b))| a + b * (1.0 + 0.037 * i as f64))
                .collect();
            let mut u_sc = vec![0; 16];
            sc::decode(&llr, &frozen, 30.0, &mut u_sc);
            assert_eq!(run(&llr, &frozen, 1).0, u_sc, "seed {seed}");
        }
    }

    #[test]
    fn dead_paths_stay_last() {
        // A rate-0 code never splits: one live path, the rest +inf.
        let frozen = vec![true; 8];
        let (u, pm) = run(&[-1.0; 8], &frozen, 4);
        assert!(u.iter().all(|&b| b == 0));
        assert!(pm[0].is_finite() && pm[1..].iter().all(|p| p.is_infinite()));
    }

    #[test]
    fn the_transform_matches_the_encoder() {
        let mut a = vec![1, 1, 0, 1, 0, 0, 1, 0];
        let mut b = a.clone();
        polar_transform(&mut a);
        encode(&mut b);
        assert_eq!(a, b);
    }
}

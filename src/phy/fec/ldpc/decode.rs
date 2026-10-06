//! Belief-propagation decoding of an LDPC code, flooding schedule: the
//! reference version, written to be read next to the algorithm.
//!
//! Follows `LDPCBPDecoder` in Sionna 2.2.1's `sionna/phy/fec/ldpc/decoding.py`
//! (flooding schedule, the "sum" variable-node update, no callbacks), including
//! where it clips, so that results match.
//!
//! The code's Tanner graph has a variable node per codeword bit and a check
//! node per parity check, joined by an edge per one in the parity-check matrix.
//! Messages travel on the edges. With `L` the channel LLR of a bit, each
//! iteration does:
//!
//! ```text
//!     1. every check node:    c2v = check_node::update(its incoming v2c)
//!     2. every variable node: total = L + sum of its incoming c2v
//!                             v2c   = total - c2v on the same edge   (extrinsic)
//! ```
//!
//! and the decision on a bit is its last `total`.
//!
//! Notable rules:
//! - inputs and outputs are logits ln(Pr(1) / Pr(0)), as everywhere in
//!   sionna-rs; the messages are LLRs ln(Pr(0) / Pr(1)), as in the literature,
//!   so the sign flips on the way in and out.
//! - with `llr_max`, the channel LLRs, every check-node and variable-node
//!   message and the totals are clipped to +-llr_max, as Sionna does.
//! - the decoder's state is the v2c messages, one per edge, in the caller's
//!   edge order. Passing it back in resumes decoding where it stopped (Sionna's
//!   `return_state` and `msg_v2c`, for iterative detection and decoding).

use super::check_node::{self, CheckNodeRule};
use crate::{Error, Result};

/// The Tanner graph: which edges meet at each node.
pub struct Graph {
    pub num_edges: usize,
    pub vn_of_edge: Vec<usize>,    // [num_edges]
    pub cn_edges: Vec<Vec<usize>>, // [num_cns][degree], edge indices
    pub vn_edges: Vec<Vec<usize>>, // [num_vns][degree]
}

impl Graph {
    /// The graph of edges `(cn_of_edge[e], vn_of_edge[e])`.
    pub fn new(
        cn_of_edge: &[usize],
        vn_of_edge: &[usize],
        num_cns: usize,
        num_vns: usize,
    ) -> Result<Self> {
        if cn_of_edge.len() != vn_of_edge.len() {
            return Err(Error::Invalid(
                "one check node and one variable node per edge".into(),
            ));
        }
        let mut cn_edges = vec![Vec::new(); num_cns];
        let mut vn_edges = vec![Vec::new(); num_vns];
        for (e, (&c, &v)) in cn_of_edge.iter().zip(vn_of_edge).enumerate() {
            if c >= num_cns || v >= num_vns {
                return Err(Error::Invalid(format!(
                    "edge {e} joins nodes ({c}, {v}) outside the graph"
                )));
            }
            cn_edges[c].push(e);
            vn_edges[v].push(e);
        }
        Ok(Self {
            num_edges: cn_of_edge.len(),
            vn_of_edge: vn_of_edge.to_vec(),
            cn_edges,
            vn_edges,
        })
    }

    pub fn num_vns(&self) -> usize {
        self.vn_edges.len()
    }
}

/// How to decode.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub rule: CheckNodeRule,
    pub num_iter: usize,
    pub llr_max: Option<f64>, // clip messages to +-llr_max; None for no clipping
}

/// Decodes one codeword.
///
/// - `llr_ch`: `[num_vns]` channel logits;
/// - `state`: `[num_edges]` v2c messages (logits) to resume from, or None to
///   start from the channel;
/// - `x_hat`: `[num_vns]` output logits;
/// - `state_out`: `[num_edges]` the v2c messages (logits) at the end.
pub fn decode(
    graph: &Graph,
    options: Options,
    llr_ch: &[f64],
    state: Option<&[f64]>,
    x_hat: &mut [f64],
    state_out: &mut [f64],
) {
    let clip = |x: f64| match options.llr_max {
        Some(m) => x.clamp(-m, m),
        None => x,
    };
    // Logits to LLRs.
    let llr: Vec<f64> = llr_ch.iter().map(|&l| -clip(l)).collect();
    let mut v2c: Vec<f64> = match state {
        Some(s) => s.iter().map(|&m| -m).collect(),
        None => graph.vn_of_edge.iter().map(|&v| llr[v]).collect(),
    };
    let mut c2v = vec![0.0; graph.num_edges];
    let mut total = llr.clone();

    let mut incoming = Vec::new();
    let mut outgoing = Vec::new();
    for _ in 0..options.num_iter {
        // 1. Check nodes.
        for edges in &graph.cn_edges {
            incoming.clear();
            incoming.extend(edges.iter().map(|&e| v2c[e]));
            outgoing.resize(edges.len(), 0.0);
            check_node::update(options.rule, &incoming, &mut outgoing);
            for (&e, &y) in edges.iter().zip(&outgoing) {
                c2v[e] = clip(y);
            }
        }
        // 2. Variable nodes.
        for (v, edges) in graph.vn_edges.iter().enumerate() {
            let sum: f64 = edges.iter().map(|&e| c2v[e]).sum::<f64>() + llr[v];
            for &e in edges {
                v2c[e] = clip(sum - c2v[e]);
            }
            total[v] = clip(sum);
        }
    }

    for (x, &t) in x_hat.iter_mut().zip(&total) {
        *x = -t;
    }
    for (s, &m) in state_out.iter_mut().zip(&v2c) {
        *s = -m;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The (7, 4) Hamming code: three checks of four bits each.
    fn hamming() -> Graph {
        let rows = [[0, 1, 2, 4], [0, 1, 3, 5], [0, 2, 3, 6]];
        let (cn, vn): (Vec<usize>, Vec<usize>) = rows
            .iter()
            .enumerate()
            .flat_map(|(c, r)| r.iter().map(move |&v| (c, v)))
            .unzip();
        Graph::new(&cn, &vn, 3, 7).unwrap()
    }

    fn options(rule: CheckNodeRule, num_iter: usize) -> Options {
        Options {
            rule,
            num_iter,
            llr_max: Some(20.0),
        }
    }

    #[test]
    fn corrects_one_flipped_bit() {
        // The all-zero codeword (logits negative), with bit 3 received wrongly.
        let mut llr = vec![-3.0; 7];
        llr[3] = 1.0;
        for rule in [
            CheckNodeRule::BoxplusPhi,
            CheckNodeRule::Boxplus,
            CheckNodeRule::MinSum,
        ] {
            let (mut x, mut s) = (vec![0.0; 7], vec![0.0; 12]);
            decode(&hamming(), options(rule, 5), &llr, None, &mut x, &mut s);
            assert!(x.iter().all(|&l| l < 0.0), "{rule:?}: {x:?}");
        }
    }

    #[test]
    fn no_iterations_return_the_channel() {
        let llr = [0.5, -1.0, 2.0, -0.1, 25.0, 0.0, -3.0];
        let (mut x, mut s) = (vec![0.0; 7], vec![0.0; 12]);
        decode(
            &hamming(),
            options(CheckNodeRule::BoxplusPhi, 0),
            &llr,
            None,
            &mut x,
            &mut s,
        );
        assert_eq!(x[..4], llr[..4]);
        assert_eq!(x[4], 20.0); // clipped
    }

    #[test]
    fn resuming_continues_where_decoding_stopped() {
        // One iteration, then one more from the state, equal two at once: the
        // check nodes overwrite every c2v message before it is read, so
        // starting them again from zero changes nothing.
        let llr = [0.5, -1.0, 2.0, -0.1, 1.5, 0.3, -3.0];
        let g = hamming();
        let opts = options(CheckNodeRule::MinSum, 1);
        let (mut x, mut s) = (vec![0.0; 7], vec![0.0; 12]);
        decode(&g, opts, &llr, None, &mut x, &mut s);
        let (mut x2, mut s2) = (vec![0.0; 7], vec![0.0; 12]);
        decode(&g, opts, &llr, Some(&s), &mut x2, &mut s2);
        let (mut x3, mut s3) = (vec![0.0; 7], vec![0.0; 12]);
        decode(
            &g,
            Options {
                num_iter: 2,
                ..opts
            },
            &llr,
            None,
            &mut x3,
            &mut s3,
        );
        assert_eq!(x2, x3);
        assert_eq!(s2, s3);
    }

    #[test]
    fn edges_outside_the_graph_are_refused() {
        assert!(Graph::new(&[0, 3], &[0, 1], 3, 7).is_err());
    }
}

//! The check-node updates of belief-propagation decoding.
//!
//! Follows `cn_update_phi`, `cn_update_tanh`, `cn_update_minsum` and
//! `cn_update_offset_minsum` in Sionna 2.2.1's `sionna/phy/fec/ldpc/decoding.py`,
//! including their numerical guards, so that results match.
//!
//! A check node with incoming messages `x_1..x_d` (LLRs ln(Pr(0) / Pr(1)) from
//! its variable nodes) sends each of them back an extrinsic message, computed
//! from all the others:
//!
//! ```text
//!     boxplus:        y_i = 2 atanh( prod_{j != i} tanh(x_j / 2) )
//!     boxplus-phi:    y_i = sign_i * phi( sum_{j != i} phi(|x_j|) ),  phi(x) = -ln tanh(x/2)
//!     min-sum:        y_i = sign_i * min_{j != i} |x_j|
//!     offset min-sum: y_i = sign_i * max( min_{j != i} |x_j| - 0.5, 0 )
//! ```
//!
//! with `sign_i` the product of the other messages' signs (zero counts as
//! positive).

/// The check-node rule: Sionna's `cn_update` names in comments.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CheckNodeRule {
    BoxplusPhi,   // "boxplus-phi", exact
    Boxplus,      // "boxplus", exact
    MinSum,       // "minsum"
    OffsetMinSum, // "offset-minsum", offset 0.5
}

/// Sionna's stand-in for "no message" in the minimum: a check node of degree 1
/// sends this (plus its one message's magnitude), clipped by the decoder.
const NO_MESSAGE: f64 = 1e6;

/// Writes the extrinsic messages of one check node into `out`.
pub fn update(rule: CheckNodeRule, x: &[f64], out: &mut [f64]) {
    debug_assert_eq!(x.len(), out.len());
    match rule {
        CheckNodeRule::BoxplusPhi => boxplus_phi(x, out),
        CheckNodeRule::Boxplus => boxplus(x, out),
        CheckNodeRule::MinSum => min_sum(x, 0.0, out),
        CheckNodeRule::OffsetMinSum => min_sum(x, 0.5, out),
    }
}

fn sign(x: f64) -> f64 {
    if x < 0.0 { -1.0 } else { 1.0 }
}

/// The product of every message's sign; dividing by (= multiplying by) one's
/// own sign leaves the extrinsic sign.
fn total_sign(x: &[f64]) -> f64 {
    x.iter().map(|&v| sign(v)).product()
}

// ---------------------------------------------------------------------------
// Exact rules

/// phi(x) = -ln tanh(x/2) = ln((e^x + 1) / (e^x - 1)), its own inverse. The
/// argument is clamped (Sionna's double-precision bounds) so that neither the
/// exponential overflows nor the difference vanishes.
fn phi(x: f64) -> f64 {
    let x = x.clamp(1e-12, 28.324079);
    (x.exp() + 1.0).ln() - (x.exp() - 1.0).ln()
}

fn boxplus_phi(x: &[f64], out: &mut [f64]) {
    let signs = total_sign(x);
    let total: f64 = x.iter().map(|v| phi(v.abs())).sum();
    for (y, &v) in out.iter_mut().zip(x) {
        *y = signs * sign(v) * phi(total - phi(v.abs()));
    }
}

fn boxplus(x: &[f64], out: &mut [f64]) {
    // tanh(x/2) of each message, never exactly 0 so that the division below
    // works; the extrinsic product is the full product divided by one's own.
    let t: Vec<f64> = x
        .iter()
        .map(|v| match (v / 2.0).tanh() {
            0.0 => 1e-12,
            t => t,
        })
        .collect();
    let product: f64 = t.iter().product();
    let limit = 1.0 - 1e-7; // keeps atanh finite
    for (y, &ti) in out.iter_mut().zip(&t) {
        let e = (1.0 / ti) * product;
        let e = if e.abs() < 1e-7 {
            0.0
        } else {
            e.clamp(-limit, limit)
        };
        *y = 2.0 * e.atanh();
    }
}

// ---------------------------------------------------------------------------
// Min-sum

/// The smallest of the others' magnitudes is the node's minimum, except on
/// the edge holding it, which gets the second smallest; when two edges share
/// the minimum, every edge gets the minimum.
fn min_sum(x: &[f64], offset: f64, out: &mut [f64]) {
    let signs = total_sign(x);
    let smallest = x.iter().map(|v| v.abs()).fold(f64::INFINITY, f64::min);
    let holders = x.iter().filter(|v| v.abs() == smallest).count();
    // Sionna finds the second smallest as a distance above the smallest and
    // adds the smallest back; kept so that results match bit for bit.
    let above = x
        .iter()
        .map(|v| v.abs() - smallest)
        .filter(|&d| d != 0.0)
        .fold(NO_MESSAGE, f64::min);
    let second = above + smallest;
    for (y, &v) in out.iter_mut().zip(x) {
        let others = if v.abs() == smallest && holders == 1 {
            second
        } else {
            smallest
        };
        *y = signs * sign(v) * (others - offset).max(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(rule: CheckNodeRule, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; x.len()];
        update(rule, x, &mut out);
        out
    }

    #[test]
    fn exact_rules_agree() {
        let x = [1.3, -0.4, 2.2, 0.9];
        let (a, b) = (
            run(CheckNodeRule::BoxplusPhi, &x),
            run(CheckNodeRule::Boxplus, &x),
        );
        for (a, b) in a.iter().zip(&b) {
            assert!((a - b).abs() < 1e-9, "{a} {b}");
        }
    }

    #[test]
    fn boxplus_of_two_is_the_other_message() {
        // With two edges, each extrinsic message is the other incoming one.
        let out = run(CheckNodeRule::Boxplus, &[1.5, -0.7]);
        assert!(
            (out[0] - -0.7).abs() < 1e-9 && (out[1] - 1.5).abs() < 1e-9,
            "{out:?}"
        );
    }

    #[test]
    fn min_sum_uses_the_second_minimum_on_the_minimum_edge() {
        let out = run(CheckNodeRule::MinSum, &[0.5, -2.0, 3.0]);
        assert_eq!(out, [-2.0, 0.5, -0.5]);
        // A shared minimum: every edge gets it.
        let out = run(CheckNodeRule::MinSum, &[0.5, -0.5, 3.0]);
        assert_eq!(out, [-0.5, 0.5, -0.5]);
    }

    #[test]
    fn the_offset_never_flips_a_sign() {
        let out = run(CheckNodeRule::OffsetMinSum, &[0.2, 1.0, -3.0]);
        assert_eq!(out, [-0.5, -0.0, 0.0]);
    }
}

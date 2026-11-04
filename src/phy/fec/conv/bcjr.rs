//! BCJR decoding of a convolutional code: the reference version.
//!
//! Follows `BCJRDecoder` in Sionna 2.2.1's `sionna/phy/fec/conv/decoding.py`
//! (Bahl, Cocke, Jelinek, Raviv, 1974), step for step as the PyTorch
//! reference (`python/sionna_rs/phy/fec/conv/decoding.py`) writes it.
//!
//! In the log domain, the branch from state s on input u at step t weighs
//!
//! ```text
//!     gamma_t(s, u) = -1/2 sum_j (1 - 2 b_j) y_j  -  1/2 (1 - 2 u) la_t
//! ```
//!
//! over the bits b_j of its output symbol, with channel logits y and a priori
//! logits la. Then, with the semiring (+, *) of each algorithm,
//!
//! ```text
//!     alpha_{t+1}(s') = sum over s -> s' of alpha_t(s) gamma_t(s, u)
//!     beta_t(s)       = sum over u of gamma_t(s, u) beta_{t+1}(s'(s, u))
//!     L_t             = log P_t(1) / P_t(0),
//!     P_t(u)          = sum over s of alpha_t(s) gamma_t(s, u) beta_{t+1}(s'(s, u))
//! ```
//!
//! - `Map`: probabilities, `exp(gamma)`, with alpha and beta normalised to sum
//!   to one at every step;
//! - `Log`: logs, with log-sum-exp as the sum and + as the product;
//! - `MaxLog`: as `Log`, with the maximum as the sum.
//!
//! alpha starts in the zero state; beta ends there for a terminated code and
//! is uniform otherwise.

use super::trellis::Trellis;

/// The flavour of BCJR.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algorithm {
    Map,
    Log,
    MaxLog,
}

impl Algorithm {
    fn log_domain(self) -> bool {
        self != Algorithm::Map
    }

    /// The semiring product.
    fn times(self, a: f64, b: f64) -> f64 {
        if self.log_domain() { a + b } else { a * b }
    }

    /// The semiring sum of `x`.
    fn combine(self, x: impl Iterator<Item = f64> + Clone) -> f64 {
        match self {
            Algorithm::Map => x.sum(),
            Algorithm::MaxLog => x.fold(f64::NEG_INFINITY, f64::max),
            Algorithm::Log => {
                let m = x.clone().fold(f64::NEG_INFINITY, f64::max);
                if m == f64::NEG_INFINITY {
                    return m;
                }
                x.map(|v| (v - m).exp()).sum::<f64>().ln() + m
            }
        }
    }

    /// Divides probabilities by their sum; logs are left alone.
    fn normalise(self, x: &mut [f64]) {
        if !self.log_domain() {
            let total: f64 = x.iter().sum();
            x.iter_mut().for_each(|v| *v /= total);
        }
    }
}

/// The branch weights of step t, `gamma[s][u]`, in the algorithm's domain.
fn gamma(tr: &Trellis, y_t: &[f64], la_t: f64, alg: Algorithm, out: &mut [[f64; 2]]) {
    let sym_metric = |sym: usize| {
        let dot: f64 = (0..tr.conv_n)
            .map(|j| (1.0 - 2.0 * f64::from(tr.bit(sym, j))) * y_t[j])
            .sum();
        -0.5 * dot
    };
    for (s, g) in out.iter_mut().enumerate() {
        for (u, sign) in [(0, 1.0), (1, -1.0)] {
            let w = sym_metric(tr.op_by_fromnode[s][u]) - 0.5 * la_t * sign;
            g[u] = if alg.log_domain() { w } else { w.exp() };
        }
    }
}

/// Decodes one codeword `y` (`[num_syms conv_n]`) with a priori logits
/// `llr_a` (`[num_syms]`) into the a posteriori logits of every trellis
/// input, `llr` (`[num_syms]`).
pub fn decode(
    tr: &Trellis,
    y: &[f64],
    llr_a: &[f64],
    alg: Algorithm,
    terminate: bool,
    llr: &mut [f64],
) {
    let ns = tr.ns;
    let num_syms = llr.len();
    assert!(y.len() == num_syms * tr.conv_n && llr_a.len() == num_syms);
    let (zero, one) = if alg.log_domain() {
        (f64::NEG_INFINITY, 0.0)
    } else {
        (0.0, 1.0)
    };
    let mut start = vec![zero; ns];
    start[0] = one;

    // Forward: alpha_t for t = 0..=num_syms, [num_syms + 1][ns].
    let mut alpha = vec![0.0; (num_syms + 1) * ns];
    alpha[..ns].copy_from_slice(&start);
    let mut g = vec![[0.0; 2]; ns];
    for t in 0..num_syms {
        gamma(
            tr,
            &y[t * tr.conv_n..(t + 1) * tr.conv_n],
            llr_a[t],
            alg,
            &mut g,
        );
        let (done, rest) = alpha.split_at_mut((t + 1) * ns);
        let (prev, next) = (&done[t * ns..], &mut rest[..ns]);
        for (s, a) in next.iter_mut().enumerate() {
            *a = alg.combine((0..2).map(|i| {
                let from = tr.from_nodes[s][i];
                alg.times(prev[from], g[from][tr.ip_by_tonode[s][i]])
            }));
        }
        alg.normalise(next);
    }

    // Backward, with the output logits on the way.
    let mut beta = if terminate {
        start
    } else {
        let uniform = 1.0 / ns as f64;
        vec![
            if alg.log_domain() {
                uniform.ln()
            } else {
                uniform
            };
            ns
        ]
    };
    let mut through = vec![[0.0; 2]; ns];
    for t in (0..num_syms).rev() {
        gamma(
            tr,
            &y[t * tr.conv_n..(t + 1) * tr.conv_n],
            llr_a[t],
            alg,
            &mut g,
        );
        for s in 0..ns {
            for u in 0..2 {
                through[s][u] = alg.times(g[s][u], beta[tr.to_nodes[s][u]]);
            }
        }
        let a = &alpha[t * ns..(t + 1) * ns];
        let [p0, p1] = [0, 1].map(|u| alg.combine((0..ns).map(|s| alg.times(a[s], through[s][u]))));
        llr[t] = if alg.log_domain() {
            p1 - p0
        } else {
            (p1 / p0).ln()
        };
        for (b, th) in beta.iter_mut().zip(&through) {
            *b = alg.combine(th.iter().copied());
        }
        alg.normalise(&mut beta);
    }
}

#[cfg(test)]
mod tests {
    use super::super::trellis::{encode, tests::*};
    use super::super::viterbi;
    use super::*;

    const ALGORITHMS: [Algorithm; 3] = [Algorithm::Map, Algorithm::Log, Algorithm::MaxLog];

    fn noisy(cw: &[u8], seed: u32) -> Vec<f64> {
        let mut state = seed;
        cw.iter()
            .map(|&b| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
                let noise = f64::from((state >> 8) & 0xffff) / 65536.0 * 3.0 - 1.5;
                (2.0 * f64::from(b) - 1.0) * 1.5 + noise
            })
            .collect()
    }

    #[test]
    fn decodes_clean_codewords() {
        for (gen_poly, rsc, num_term) in [
            (vec!["101", "111"], false, 0),
            (vec!["1011", "1101"], true, 3),
        ] {
            let tr = trellis(&gen_poly, rsc);
            let u = bits(30, 9);
            let num_syms = 30 + num_term;
            let mut cw = vec![0; num_syms * tr.conv_n];
            encode(&tr, &u, num_term, &mut cw);
            let y: Vec<f64> = cw
                .iter()
                .map(|&b| if b == 1 { 4.0 } else { -4.0 })
                .collect();
            for alg in ALGORITHMS {
                let mut llr = vec![0.0; num_syms];
                decode(&tr, &y, &vec![0.0; num_syms], alg, num_term > 0, &mut llr);
                let u_hat: Vec<u8> = llr[..30].iter().map(|&l| u8::from(l > 0.0)).collect();
                assert_eq!(u_hat, u, "{alg:?}");
            }
        }
    }

    #[test]
    fn map_and_log_agree_and_maxlog_follows_viterbi() {
        let tr = trellis(&["1011", "1101", "1111"], false);
        let mut cw = vec![0; 3 * 40];
        encode(&tr, &bits(40, 4), 0, &mut cw);
        let y = noisy(&cw, 11);
        let la = vec![0.0; 40];
        let [map, log, maxlog] = ALGORITHMS.map(|alg| {
            let mut llr = vec![0.0; 40];
            decode(&tr, &y, &la, alg, false, &mut llr);
            llr
        });
        for (a, b) in map.iter().zip(&log) {
            assert!((a - b).abs() <= 1e-9 * a.abs().max(1.0), "{a} {b}");
        }
        // Max-log decisions are those of the maximum-likelihood path.
        let mut path = vec![0; 40];
        viterbi::decode(&tr, &y, false, false, &mut path);
        let decided: Vec<u8> = maxlog.iter().map(|&l| u8::from(l > 0.0)).collect();
        assert_eq!(decided, path);
    }

    #[test]
    fn a_priori_logits_shift_the_output() {
        let tr = trellis(&["101", "111"], false);
        let y = vec![0.0; 2 * 10];
        let la: Vec<f64> = (0..10).map(|t| f64::from(t) - 4.5).collect();
        let mut llr = vec![0.0; 10];
        decode(&tr, &y, &la, Algorithm::Log, false, &mut llr);
        // With no channel information, the a posteriori logit is the a priori one.
        for (l, a) in llr.iter().zip(&la) {
            assert!((l - a).abs() < 1e-12, "{l} {a}");
        }
    }
}

//! Gradients of the demapper's LLRs with respect to the received symbols and
//! the noise variance.
//!
//! Sionna gets these from PyTorch's autograd through `Demapper`
//! (`sionna/phy/mapping.py`); here they are derived by hand, so the CUDA
//! kernel can compute them in one pass.
//!
//! With `g(i)` the incoming gradient of bit `i`'s LLR and `w_b(i, c)` the share
//! that point `c` has in the sum over set `b` of bit `i` (`e^{z(c)}` normalised
//! over the set for "app"; 1 for the largest term and 0 elsewhere for
//! "maxlog"), the chain rule gives, per symbol,
//!
//! ```text
//!     W(c)      = sum_i g(i) * ( w_1(i, c) - w_0(i, c) )
//!     grad_y    = sum_c W(c) * -2 (y - c) / no       (real and imaginary parts)
//!     grad_no   = sum_c W(c) * |y - c|^2 / no^2
//! ```

use super::demap::{Method, exponents, label_bit, log_sum_exp};

/// The gradients of `sum_i grad_llr[i] * LLR(i)` for one symbol: `(grad_y,
/// grad_no)`, with `grad_y` as a (real, imaginary) pair.
pub fn demap_grad_symbol(
    grad_llr: &[f64],
    y: (f64, f64),
    no: f64,
    points: &[(f64, f64)],
    method: Method,
) -> ((f64, f64), f64) {
    let num_bits = grad_llr.len();
    assert_eq!(points.len(), 1 << num_bits, "2^num_bits points");
    let z = exponents(y, no, points);

    // W(c): how much each constellation point contributes, over all bits.
    let mut w = vec![0.0; points.len()];
    for (i, &g) in grad_llr.iter().enumerate() {
        for (bit, sign) in [(true, 1.0), (false, -1.0)] {
            let set: Vec<usize> = (0..points.len())
                .filter(|&m| label_bit(m, i, num_bits) == bit)
                .collect();
            match method {
                Method::App => {
                    let lse = log_sum_exp(set.iter().map(|&m| z[m]));
                    for &m in &set {
                        w[m] += sign * g * (z[m] - lse).exp();
                    }
                }
                Method::MaxLog => {
                    // The largest term takes all of the gradient. Ties go to the
                    // lowest point index, as `torch.max` does.
                    let best = set
                        .iter()
                        .copied()
                        .reduce(|a, b| if z[b] > z[a] { b } else { a })
                        .expect("each bit splits the constellation in two");
                    w[best] += sign * g;
                }
            }
        }
    }

    let mut grad_y = (0.0, 0.0);
    let mut grad_no = 0.0;
    for (m, &(pr, pi)) in points.iter().enumerate() {
        let (dr, di) = (y.0 - pr, y.1 - pi);
        grad_y.0 += w[m] * -2.0 * dr / no;
        grad_y.1 += w[m] * -2.0 * di / no;
        grad_no += w[m] * (dr * dr + di * di) / (no * no);
    }
    (grad_y, grad_no)
}

/// [`demap_grad_symbol`] for a batch: `grad_llr` is `[n, num_bits]`,
/// flattened. Returns one `grad_y` pair and one `grad_no` per symbol.
pub fn demap_grad(
    grad_llr: &[f64],
    y: &[(f64, f64)],
    no: &[f64],
    points: &[(f64, f64)],
    method: Method,
) -> (Vec<(f64, f64)>, Vec<f64>) {
    assert_eq!(y.len(), no.len(), "one noise variance per symbol");
    let num_bits = points.len().trailing_zeros() as usize;
    assert_eq!(grad_llr.len(), y.len() * num_bits, "one gradient per LLR");

    grad_llr
        .chunks(num_bits)
        .zip(y.iter().zip(no))
        .map(|(g, (&yk, &nok))| demap_grad_symbol(g, yk, nok, points, method))
        .unzip()
}

#[cfg(test)]
mod tests {
    use super::super::demap::demap_symbol;
    use super::*;

    /// 16-QAM, unnormalised: Gray-coded {±1, ±3} in each dimension, enough to
    /// exercise sets with more than one point.
    fn qam16() -> Vec<(f64, f64)> {
        let pam = |b0: usize, b1: usize| {
            let (s0, s1) = (1.0 - 2.0 * b0 as f64, 1.0 - 2.0 * b1 as f64);
            s0 * (2.0 - s1)
        };
        (0..16)
            .map(|m| (pam(m >> 3 & 1, m >> 1 & 1), pam(m >> 2 & 1, m & 1)))
            .collect()
    }

    /// `sum_i g(i) * LLR(i)` for one symbol, the function the gradient is of.
    fn weighted(g: &[f64], y: (f64, f64), no: f64, points: &[(f64, f64)], method: Method) -> f64 {
        let mut llr = vec![0.0; g.len()];
        demap_symbol(y, no, points, method, &mut llr);
        g.iter().zip(&llr).map(|(a, b)| a * b).sum()
    }

    #[test]
    fn matches_finite_differences() {
        let points = qam16();
        let g = [0.3, -1.2, 0.7, 2.0];
        let (y, no, h) = ((0.9, -2.2), 1.7, 1e-6);
        for method in [Method::App, Method::MaxLog] {
            let ((gr, gi), gno) = demap_grad_symbol(&g, y, no, &points, method);
            let f = |y, no| weighted(&g, y, no, &points, method);
            let num_r = (f((y.0 + h, y.1), no) - f((y.0 - h, y.1), no)) / (2.0 * h);
            let num_i = (f((y.0, y.1 + h), no) - f((y.0, y.1 - h), no)) / (2.0 * h);
            let num_no = (f(y, no + h) - f(y, no - h)) / (2.0 * h);
            for (got, want) in [(gr, num_r), (gi, num_i), (gno, num_no)] {
                assert!((got - want).abs() < 1e-6, "{method:?}: {got} vs {want}");
            }
        }
    }
}

//! The trellis of a rate-1/n convolutional code, and encoding along it: the
//! reference version.
//!
//! Follows `Trellis` and `ConvEncoder` in Sionna 2.2.1's
//! `sionna/phy/fec/conv/utils.py` and `encoding.py`. The tables are built in
//! Python (`sionna_rs.phy.fec.conv.utils.Trellis`); the engine takes two of
//! them and derives the rest here, in the same order:
//!
//! ```text
//!     to_nodes[s][u]        next state from state s on input u
//!     op_by_fromnode[s][u]  output symbol of that transition, n bits, first
//!                           generator in the most significant bit
//!     from_nodes[t][i]      the i-th state leading to t, counted over u = 0
//!                           then u = 1, each over s = 0, 1, ...
//!     ip_by_tonode[t][i]    the input of that transition
//! ```
//!
//! A state is the shift register read with the newest bit most significant,
//! so a transition shifts in a zero exactly when it lands in the lower half of
//! the states. Termination takes that input `mu` times: a zero for a
//! feed-forward code, the feedback bit for a recursive one.

use crate::{Error, Result};

/// The transitions of a code with `ns` states and `conv_n` output bits.
#[derive(Clone, Debug)]
pub struct Trellis {
    pub ns: usize,
    pub conv_n: usize,
    pub to_nodes: Vec<[usize; 2]>,
    pub op_by_fromnode: Vec<[usize; 2]>,
    pub from_nodes: Vec<[usize; 2]>,
    pub ip_by_tonode: Vec<[usize; 2]>,
}

impl Trellis {
    /// The trellis of `[ns, 2]` tables `to_nodes` and `op_by_fromnode`.
    pub fn new(to_nodes: &[i32], op_by_fromnode: &[i32], conv_n: usize) -> Result<Self> {
        let ns = to_nodes.len() / 2;
        if ns < 2 || !ns.is_power_of_two() || to_nodes.len() != 2 * ns {
            return Err(Error::Invalid(format!(
                "the trellis must have a power-of-two number of states of at least 2, got {ns}"
            )));
        }
        if op_by_fromnode.len() != 2 * ns || !(1..=8).contains(&conv_n) {
            return Err(Error::Invalid(format!(
                "the output table must be [{ns}, 2] with 1 to 8 output bits, got {} entries \
                 and {conv_n} bits",
                op_by_fromnode.len()
            )));
        }
        let entry = |table: &[i32], i: usize, below: usize, what: &str| -> Result<usize> {
            usize::try_from(table[i])
                .ok()
                .filter(|&v| v < below)
                .ok_or_else(|| Error::Invalid(format!("{what} {} is out of range", table[i])))
        };
        let mut to = vec![[0; 2]; ns];
        let mut op = vec![[0; 2]; ns];
        for s in 0..ns {
            for u in 0..2 {
                to[s][u] = entry(to_nodes, 2 * s + u, ns, "next state")?;
                op[s][u] = entry(op_by_fromnode, 2 * s + u, 1 << conv_n, "output symbol")?;
            }
            if (to[s][0] < ns / 2) == (to[s][1] < ns / 2) {
                return Err(Error::Invalid(format!(
                    "exactly one input of state {s} must shift in a zero"
                )));
            }
        }

        let mut from = vec![[0; 2]; ns];
        let mut ip = vec![[0; 2]; ns];
        let mut arrivals = vec![0; ns];
        for u in 0..2 {
            for (s, next) in to.iter().enumerate() {
                let t = next[u];
                if arrivals[t] == 2 {
                    return Err(Error::Invalid(format!(
                        "state {t} is reached by more than two transitions"
                    )));
                }
                (from[t][arrivals[t]], ip[t][arrivals[t]]) = (s, u);
                arrivals[t] += 1;
            }
        }
        Ok(Self {
            ns,
            conv_n,
            to_nodes: to,
            op_by_fromnode: op,
            from_nodes: from,
            ip_by_tonode: ip,
        })
    }

    /// The input that takes state `s` one step towards the zero state.
    pub fn term_input(&self, s: usize) -> usize {
        usize::from(self.to_nodes[s][0] >= self.ns / 2)
    }

    /// Bit `j` of output symbol `sym`, the first generator's first.
    pub fn bit(&self, sym: usize, j: usize) -> u8 {
        ((sym >> (self.conv_n - 1 - j)) & 1) as u8
    }
}

/// Encodes `bits` (`[k]`, 0 or 1) from the zero state, then `num_term`
/// terminating steps, into `cw` (`[(k + num_term) conv_n]`).
pub fn encode(tr: &Trellis, bits: &[u8], num_term: usize, cw: &mut [u8]) {
    assert_eq!(cw.len(), (bits.len() + num_term) * tr.conv_n);
    let mut state = 0;
    let inputs = bits
        .iter()
        .map(|&b| Some(usize::from(b)))
        .chain(std::iter::repeat_n(None, num_term));
    for (input, out) in inputs.zip(cw.chunks_mut(tr.conv_n)) {
        let u = input.unwrap_or_else(|| tr.term_input(state));
        let sym = tr.op_by_fromnode[state][u];
        for (j, o) in out.iter_mut().enumerate() {
            *o = tr.bit(sym, j);
        }
        state = tr.to_nodes[state][u];
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// The tables of a code, built as `Trellis` in `utils.py` builds them.
    pub fn tables(gen_poly: &[&str], rsc: bool) -> (Vec<i32>, Vec<i32>) {
        let polys: Vec<Vec<u32>> = gen_poly
            .iter()
            .map(|p| p.bytes().map(|b| u32::from(b - b'0')).collect())
            .collect();
        let mu = polys[0].len() - 1;
        let ns = 1usize << mu;
        let (mut to, mut op) = (vec![0; 2 * ns], vec![0; 2 * ns]);
        for s in 0..ns {
            let state: Vec<u32> = (0..mu).map(|i| ((s >> (mu - 1 - i)) & 1) as u32).collect();
            for u in 0..2u32 {
                let feedback: u32 = state.iter().zip(&polys[0][1..]).map(|(a, b)| a * b).sum();
                let fed = if rsc { u ^ (feedback % 2) } else { u };
                let register: Vec<u32> = std::iter::once(fed).chain(state.clone()).collect();
                let t = register[..mu].iter().fold(0, |acc, &b| 2 * acc + b);
                let out = polys.iter().fold(0, |acc, p| {
                    let bit: u32 = register.iter().zip(p).map(|(a, b)| a * b).sum();
                    2 * acc + bit % 2
                });
                to[2 * s + u as usize] = t as i32;
                op[2 * s + u as usize] = out as i32;
            }
        }
        (to, op)
    }

    pub fn trellis(gen_poly: &[&str], rsc: bool) -> Trellis {
        let (to, op) = tables(gen_poly, rsc);
        Trellis::new(&to, &op, gen_poly.len()).unwrap()
    }

    pub fn bits(k: usize, seed: u32) -> Vec<u8> {
        let mut state = seed;
        (0..k)
            .map(|_| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
                ((state >> 16) & 1) as u8
            })
            .collect()
    }

    #[test]
    fn the_textbook_code_encodes_as_by_hand() {
        // (7, 5) octal: outputs u + s1 + s2 ("111") then u + s2 ("101").
        let tr = trellis(&["111", "101"], false);
        let mut cw = vec![0; 8];
        encode(&tr, &[1, 0, 1, 1], 0, &mut cw);
        assert_eq!(cw, [1, 1, 1, 0, 0, 0, 0, 1]);
    }

    #[test]
    fn termination_returns_to_the_zero_state() {
        for (gen_poly, rsc) in [(["1011", "1101"], true), (["1101", "1011"], false)] {
            let tr = trellis(&gen_poly, rsc);
            let mut state = 0;
            for &b in &bits(20, 7) {
                state = tr.to_nodes[state][usize::from(b)];
            }
            for _ in 0..3 {
                state = tr.to_nodes[state][tr.term_input(state)];
            }
            assert_eq!(state, 0);
        }
    }

    #[test]
    fn every_state_has_two_arrivals_in_python_order() {
        let tr = trellis(&["101", "111"], false);
        for t in 0..tr.ns {
            for i in 0..2 {
                assert_eq!(tr.to_nodes[tr.from_nodes[t][i]][tr.ip_by_tonode[t][i]], t);
            }
        }
        // Over u = 0 first: states 0 and 1 reach 0 on input 0.
        assert_eq!(tr.from_nodes[0], [0, 1]);
    }

    #[test]
    fn bad_tables_are_refused() {
        let (to, op) = tables(&["101", "111"], false);
        assert!(Trellis::new(&to[..6], &op[..6], 2).is_err());
        assert!(Trellis::new(&to, &op, 1).is_err()); // symbols need two bits
        let mut bad = to.clone();
        bad[1] = 0; // input 1 of state 0 no longer shifts in a one
        assert!(Trellis::new(&bad, &op, 2).is_err());
    }
}

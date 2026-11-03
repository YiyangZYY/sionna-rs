"""Generator polynomials and the trellis of a rate-1/n convolutional code.

Follows `sionna/phy/fec/conv/utils.py` in Sionna 2.2.1 (kind py). The
default polynomials are the best known codes of Moon, "Error Correction
Coding", Table 12.1 (rate 1/2) and 12.2 (rate 1/3).

States are the contents of the `mu = K - 1` shift-register cells, read as an
integer with the newest bit first (most significant). A transition takes
state `s` with input `u` to `to_nodes[s, u]` and outputs the `n` bits of
symbol `op_mat[s, to_nodes[s, u]]` (also an integer, first generator first).
For a recursive systematic code (`rsc`) the first polynomial is the feedback.
"""

import numpy as np
import torch

__all__ = ["polynomial_selector", "resolve_gen_poly", "Trellis"]

_RATE_HALF = {3: ("101", "111"), 4: ("1101", "1011"), 5: ("10011", "11011"),
              6: ("110101", "101111"), 7: ("1011011", "1111001"), 8: ("11100101", "10011111")}
_RATE_THIRD = {3: ("101", "111", "111"), 4: ("1011", "1101", "1111"),
               5: ("10101", "11011", "11111"), 6: ("100111", "101011", "111101"),
               7: ("1111001", "1100101", "1011011"),
               8: ("10010101", "11011001", "11110111")}


def polynomial_selector(rate: float, constraint_length: int) -> tuple[str, ...]:
    """The default generator polynomials for a rate (1/2 or 1/3) and K (3 to 8)."""
    if not isinstance(constraint_length, int):
        raise TypeError("constraint_length must be int.")
    if not 2 < constraint_length < 9:
        raise ValueError("Unsupported constraint_length.")
    if rate not in (1 / 2, 1 / 3):
        raise ValueError("Unsupported rate.")
    return (_RATE_HALF if rate == 1 / 2 else _RATE_THIRD)[constraint_length]


def resolve_gen_poly(gen_poly=None, rate: float | None = None,
                     constraint_length: int | None = None) -> tuple[str, ...]:
    """`gen_poly` if given and valid, else the default polynomials."""
    if gen_poly is not None:
        if not all(isinstance(p, str) for p in gen_poly):
            raise TypeError("Each element of gen_poly must be a string.")
        if not all(len(p) == len(gen_poly[0]) for p in gen_poly):
            raise ValueError("Each polynomial must be of same length.")
        if not all(set(p) <= {"0", "1"} for p in gen_poly):
            raise ValueError("Each polynomial must be a binary string of 0/1 characters.")
        return tuple(gen_poly)
    if constraint_length not in (3, 4, 5, 6, 7, 8):
        raise ValueError("Constraint length must be between 3 and 8.")
    if rate not in (1 / 2, 1 / 3):
        raise ValueError("Rate must be 1/3 or 1/2.")
    return polynomial_selector(rate, constraint_length)


def _bits(value: int, length: int) -> list[int]:
    """`value` as `length` bits, most significant first."""
    return [(value >> (length - 1 - i)) & 1 for i in range(length)]


def _int(bits) -> int:
    return int("".join(str(b) for b in bits), 2) if len(bits) else 0


class Trellis:
    """The state transitions and outputs of a rate-1/n convolutional encoder.

    All tables are `torch.int32` tensors on `device`:
    - `to_nodes[s, u]`: next state from state `s` on input `u`;
    - `from_nodes[t, i]`: the `i`-th of the two states leading to `t`;
    - `op_mat[s, t]`: output symbol of the transition `s -> t` (-1 if none);
    - `ip_by_tonode[t, i]`, `op_by_tonode[t, i]`: input and output of the
      transition from `from_nodes[t, i]` to `t`;
    - `op_by_fromnode[s, u]`: output symbol from state `s` on input `u`.
    """

    def __init__(self, gen_poly: tuple[str, ...], rsc: bool = False, device=None):
        self.gen_poly = tuple(gen_poly)
        self.rsc = rsc
        self.constraint_length = len(self.gen_poly[0])
        self.mu = self.constraint_length - 1
        self.conv_k = 1
        self.conv_n = len(self.gen_poly)
        self.ni = 2**self.conv_k
        self.ns = 2**self.mu
        if rsc and self.gen_poly[0][0] != "1":
            raise ValueError("RSC feedback polynomial must start with 1.")
        self._device = torch.device(device) if device is not None else torch.device("cpu")

        polys = [[int(b) for b in p] for p in self.gen_poly]
        to_nodes = np.full((self.ns, self.ni), -1, int)
        from_nodes = np.full((self.ns, self.ni), -1, int)
        op_mat = np.full((self.ns, self.ns), -1, int)
        ip_by_tonode = np.full((self.ns, self.ni), -1, int)
        op_by_tonode = np.full((self.ns, self.ni), -1, int)
        op_by_fromnode = np.full((self.ns, self.ni), -1, int)
        arrivals = np.zeros(self.ns, int)
        for u in range(self.ni):
            for s in range(self.ns):
                state = _bits(s, self.mu)
                # The bit shifted in: the input, plus the feedback for RSC.
                fed = u ^ (sum(a * b for a, b in zip(state, polys[0][1:])) % 2 if rsc else 0)
                register = [fed] + state
                t = _int(register[:-1])
                out = _int([sum(a * b for a, b in zip(register, p)) % 2 for p in polys])
                to_nodes[s, u] = t
                from_nodes[t, arrivals[t]] = s
                op_mat[s, t] = out
                op_by_tonode[t, arrivals[t]] = out
                ip_by_tonode[t, arrivals[t]] = u
                op_by_fromnode[s, u] = out
                arrivals[t] += 1
        self._tables = {"to_nodes": to_nodes, "from_nodes": from_nodes, "op_mat": op_mat,
                        "ip_by_tonode": ip_by_tonode, "op_by_tonode": op_by_tonode,
                        "op_by_fromnode": op_by_fromnode}
        self.to(self._device)

    @property
    def device(self) -> torch.device:
        return self._device

    def to(self, device) -> "Trellis":
        """Move the tables to `device`."""
        self._device = torch.device(device)
        for name, table in self._tables.items():
            setattr(self, name, torch.as_tensor(table, dtype=torch.int32, device=self._device))
        return self

"""5G NR LDPC encoding with rate matching.

Follows 3GPP TS 38.212 sections 5.3.2 (encoding) and 5.4.2 (rate matching and
the output interleaver), and `LDPC5GEncoder` in Sionna 2.2.1's
`sionna/phy/fec/ldpc/encoding.py`. Plain PyTorch: a few sparse products, done
as gathers.

Encoding uses the structure every 5G base graph shares. With the parity-check
matrix split as

    H = [ A  B  0 ]      s: the systematic bits (information bits and fillers)
        [ C1 C2 I ]      p_a: the first 4Z parity bits, p_b: the rest

H c = 0 gives p_a = B^-1 A s and p_b = C1 s + C2 p_a (mod 2). B^-1 has a closed
form (`_b_inverse`).
"""

import warnings

import torch
from torch import Tensor, nn

from sionna_rs.phy.fec.ldpc.base_graph import base_graph, lift, select_base_graph, select_lifting
from sionna_rs.phy.fec.ldpc.sparse_rows import matmul, padded_rows


def _shifted_identity(z: int, shift: int) -> Tensor:
    """The Z x Z identity with its columns shifted by `shift`."""
    return torch.roll(torch.eye(z, dtype=torch.int64), shift, dims=1)


def _b_inverse(bm_b: Tensor, z: int, bg: str) -> Tensor:
    """B^-1 (mod 2) as a dense `[4Z, 4Z]` 0/1 matrix.

    B is [P_a I 0 0; P_b I I 0; 0 0 I I; P_a 0 0 I] for base graph 1 and
    [P_a I 0 0; 0 I I 0; P_b 0 I I; P_a 0 0 I] for base graph 2, with P_a and
    P_b shifted identities. Solving B x = y block by block gives, with
    Q = P_a P_b^-1, every block row of B^-1 as P_b^-1 (first row), or Q with I
    added on some blocks (the rest).
    """
    p_a = int(bm_b[0, 0])
    p_b = int(bm_b[1, 0] if bg == "bg1" else bm_b[2, 0])
    eye = torch.eye(z, dtype=torch.int64)
    b_inv = _shifted_identity(z, -p_b)
    q = _shifted_identity(z, p_a) @ b_inv
    # Which blocks of rows 1..3 get I added.
    plus_i = {"bg1": [[1, 0, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]],
              "bg2": [[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 1]]}[bg]
    rows = [torch.cat([b_inv] * 4, dim=1)]
    rows += [torch.cat([q + eye * add for add in adds], dim=1) for adds in plus_i]
    return torch.cat(rows, dim=0) % 2


class LDPC5GEncoder(nn.Module):
    """5G NR LDPC encoder, with rate matching.

    :param k: information bits per codeword, 12 to 8448.
    :param n: codeword bits after rate matching; k/n must be in [1/5, 0.95].
    :param num_bits_per_symbol: if given, interleave the output for this
        modulation order (38.212 section 5.4.2.2).
    :param bg: "bg1" or "bg2" to force a base graph; chosen as 38.212 says
        if None.
    :param check_input: check that the bits are 0 or 1 on every call. Off by
        default: the check makes the CPU wait for a GPU.

    Input: `bits`, `[..., k]`, zeros and ones; optionally `rv`, a list of
    redundancy versions (0 to 3) for HARQ.

    Output: `[..., n]`, or `[..., len(rv), n]` with `rv`, the input's dtype.
    """

    def __init__(self, k: int, n: int, num_bits_per_symbol: int | None = None,
                 bg: str | None = None, check_input: bool = False,
                 device: torch.device | str | None = None):
        super().__init__()
        k, n = int(k), int(n)
        if not 12 <= k <= 8448:
            raise ValueError(f"k must be in 12..8448, got {k}")
        if not 0 <= n <= 316 * 384:
            raise ValueError(f"n must be in 0..{316 * 384}, got {n}")
        self.k, self.n, self.coderate = k, n, k / n
        if self.coderate > 0.95:
            raise ValueError(f"the coderate must be at most 0.95, got k={k}, n={n}")
        if self.coderate > 948 / 1024:
            warnings.warn(f"effective coderate above 948/1024 for n={n}, k={k}", stacklevel=2)
        if self.coderate < 1 / 5:
            raise ValueError("the coderate must be at least 1/5 (repetition is not supported)")
        self.check_input = check_input

        self.bg = select_base_graph(k, self.coderate, bg)
        self.z, self.i_ls, k_b = select_lifting(k, self.bg)
        bm = base_graph(self.bg, self.i_ls)
        z = self.z
        self.k_ldpc = k_b * z          # systematic bits: k information bits, then fillers
        self.n_ldpc = bm.shape[1] * z  # the mother codeword
        self.k_filler = self.k_ldpc - k
        self.n_cb = self.n_ldpc - 2 * z           # circular buffer: the first 2Z are punctured
        self.n_cb_comp = self.n_cb - self.k_filler  # ... without the fillers
        self.pcm_rows, self.pcm_cols = lift(bm, z)

        # The encoding matrices as padded index rows (see `sparse_rows`).
        a, b, c1, c2 = bm[:4, :k_b], bm[:4, k_b:k_b + 4], bm[4:, :k_b], bm[4:, k_b:k_b + 4]
        self.register_buffer("a", padded_rows(*lift(a, z), 4 * z, k_b * z).to(device))
        b_inv_rows, b_inv_cols = torch.nonzero(_b_inverse(b, z, self.bg), as_tuple=True)
        self.register_buffer("b_inv", padded_rows(b_inv_rows, b_inv_cols, 4 * z, 4 * z).to(device))
        num_ext = (bm.shape[0] - 4) * z
        self.register_buffer("c1", padded_rows(*lift(c1, z), num_ext, k_b * z).to(device))
        self.register_buffer("c2", padded_rows(*lift(c2, z), num_ext, 4 * z).to(device))

        self.num_bits_per_symbol = num_bits_per_symbol
        if num_bits_per_symbol is not None:
            out_int = output_interleaver(n, num_bits_per_symbol)
            self.register_buffer("out_int", out_int.to(device))
            self.register_buffer("out_int_inv", torch.argsort(out_int).to(device))

    @property
    def pcm(self) -> Tensor:
        """The parity-check matrix, `[n_ldpc - k_ldpc, n_ldpc]`, sparse."""
        shape = (self.n_ldpc - self.k_ldpc, self.n_ldpc)
        return torch.sparse_coo_tensor(torch.stack([self.pcm_rows, self.pcm_cols]),
                                       torch.ones(len(self.pcm_rows)), shape,
                                       check_invariants=True).coalesce()

    @property
    def rv_starts(self) -> list[int]:
        """Where each redundancy version starts in the circular buffer, k0 of
        38.212 Table 5.4.2.1-2 (with N_cb = N, no limited buffer)."""
        coeffs, cols = ([0, 17, 33, 56], 66) if self.bg == "bg1" else ([0, 13, 25, 43], 50)
        return [(c * self.n_cb // (cols * self.z)) * self.z for c in coeffs]

    def get_start_positions_comp(self, rv: list[int]) -> list[int]:
        """The start of each redundancy version in the buffer without fillers."""
        _check_rv(rv)
        filler_start = self.k - 2 * self.z
        starts = []
        for k0 in (self.rv_starts[i] for i in rv):
            if self.k_filler > 0 and k0 >= filler_start:
                k0 = filler_start if k0 < filler_start + self.k_filler else k0 - self.k_filler
            starts.append(k0)
        return starts

    def encode(self, s: Tensor) -> Tensor:
        """The mother codeword `[batch, n_ldpc]` of systematic bits `s`
        (`[batch, k_ldpc]`, 0.0 and 1.0). The sums are small integers, exact
        in float32, which gathers and sums faster than an integer type."""
        p_a = matmul(self.b_inv, matmul(self.a, s))
        p_b = matmul(self.c1, s) + matmul(self.c2, p_a)
        return torch.cat([s, p_a, p_b], dim=1) % 2

    def forward(self, bits: Tensor, rv: list[int] | None = None) -> Tensor:
        if bits.shape[-1] != self.k:
            raise ValueError(f"the last dimension must be k={self.k}, got {list(bits.shape)}")
        if self.check_input and not ((bits == 0) | (bits == 1)).all():
            raise ValueError("the bits must be 0 or 1")
        if rv is not None:
            rv = list(rv)
            _check_rv(rv)
        u = bits.reshape(-1, self.k).to(torch.float32)
        fillers = u.new_zeros(u.shape[0], self.k_filler)
        c = self.encode(torch.cat([u, fillers], dim=1))

        # The circular buffer: without the fillers and the first 2Z bits.
        buffer = torch.cat([c[:, :self.k], c[:, self.k_ldpc:]], dim=1)[:, 2 * self.z:]
        if rv is None:
            out = buffer[:, :self.n]
        else:
            # Each version reads n bits from its start, wrapping around.
            out = torch.stack([buffer.roll(-start, dims=1)[:, :self.n]
                               for start in self.get_start_positions_comp(rv)], dim=1)
        if self.num_bits_per_symbol is not None:
            out = out[..., self.out_int]
        shape = list(bits.shape[:-1]) + ([len(rv)] if rv is not None else []) + [self.n]
        return out.reshape(shape).to(bits.dtype)


def output_interleaver(n: int, num_bits_per_symbol: int) -> Tensor:
    """The bit interleaver of 38.212 section 5.4.2.2 as a permutation: output
    bit i + j*m is input bit i*(n/m) + j, for m bits per symbol. It writes the
    codeword row by row into m rows and reads it column by column."""
    m = num_bits_per_symbol
    if n % m:
        raise ValueError(f"n={n} must be a multiple of num_bits_per_symbol={m}")
    return torch.arange(n).reshape(m, n // m).T.flatten()


def _check_rv(rv: list[int]) -> None:
    if not rv or any(v not in (0, 1, 2, 3) for v in rv):
        raise ValueError(f"rv must be a non-empty list of 0, 1, 2 or 3, got {rv}")

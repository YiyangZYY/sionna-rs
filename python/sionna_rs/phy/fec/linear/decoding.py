"""Ordered-statistics decoding (OSD) of binary linear block codes.

Follows `OSDecoder` in Sionna 2.2.1's `sionna/phy/fec/linear/decoding.py`
(kind b; Fossorier and Lin, "Soft-decision decoding of linear block codes
based on ordered statistics", 1995). Two paths:
- the Rust engine (`sionna_rs._ops.phy.fec.linear`), on CPU in single or
  double precision; it scores candidates in double precision;
- the reference version below, in PyTorch, across the batch at once.

For each received word, with logits clipped to +-100:

1. Sort the n positions by reliability `|llr|`, most reliable first (ties
   keep their order), and
   permute the columns of G alike.
2. Gauss-Jordan eliminate G over GF(2), taking for row i the first column
   that still has a one there as its pivot. The k pivots are the most
   reliable basis (MRB): an information set. Reorder the columns as
   `[pivots | the rest]`, so G becomes systematic in the MRB.
3. The order-0 estimate re-encodes the hard decisions on the MRB.
4. For every set of up to `t` MRB positions, flip those information bits
   (add those rows of G) and keep the candidate closest to the logits.

Closeness is `mean_i log(1 + exp(llr_i (1 - 2 c_i)))`, the mean of the bit
log-likelihood penalties. Ties keep the earlier candidate: patterns are
tried by size, and in `itertools.combinations` order within a size.
The output is the decoded codeword (`n` bits), not the information bits.
"""

import itertools
import math
import warnings

import numpy as np
import torch
from torch import Tensor, nn

from sionna_rs._ops.phy.fec import linear as engine
from sionna_rs.phy.fec.coding import make_systematic, pcm2gm

__all__ = ["OSDecoder"]

LLR_MAX = 100.0  # the logits are clipped to +-LLR_MAX, as in Sionna
_CHUNK_ELEMENTS = 2**25  # candidate bits scored at once by the reference


class OSDecoder(nn.Module):
    """Decodes `[..., n]` channel logits into `[..., n]` codeword bits.

    :param enc_mat: binary generator matrix `[k, n]`, or with `is_pcm` a
        parity-check matrix `[n - k, n]`.
    :param t: the order: flip patterns of up to `t` information bits.
    :param encoder: an encoder with attribute `k` to take G from instead, by
        encoding the unit vectors.
    """

    def __init__(self, enc_mat=None, t: int = 0, is_pcm: bool = False, encoder=None,
                 dtype: torch.dtype = torch.float32, device: torch.device | str | None = None):
        super().__init__()
        if not isinstance(is_pcm, bool):
            raise TypeError("is_pcm must be bool.")
        if int(t) != t:
            raise TypeError("t must be int.")
        self.t = int(t)
        if encoder is not None:
            if getattr(encoder, "k", None) is None:
                raise ValueError("It seems as if the encoder is not initialized or has no "
                                 "attribute k.")
            eye = torch.eye(encoder.k, dtype=dtype, device=device)
            gm = encoder(eye).to(dtype)
        else:
            if enc_mat is None:
                raise ValueError("enc_mat cannot be None if no encoder is provided.")
            enc_mat = np.asarray(enc_mat)
            if not ((enc_mat == 0) | (enc_mat == 1)).all():
                raise ValueError("enc_mat must be binary.")
            if is_pcm:
                enc_mat = pcm2gm(enc_mat)
            else:
                make_systematic(enc_mat)  # raises if G is not of full rank
            gm = torch.tensor(enc_mat, dtype=dtype, device=device)
        self.register_buffer("_gm", gm)
        self._dtype = dtype

        num_symbols = math.comb(self.n, self.t) * self.n
        if num_symbols > 1e11:
            raise ResourceWarning("Due to its high complexity, OSD is not feasible for the "
                                  "selected parameters. Please consider using a smaller value "
                                  "for t.")
        if num_symbols > 1e9:
            warnings.warn(f"Required memory complexity is large for the given code parameters "
                          f"and t={t}.", UserWarning, stacklevel=2)

    @property
    def gm(self) -> Tensor:
        return self._gm

    @property
    def k(self) -> int:
        return self._gm.shape[0]

    @property
    def n(self) -> int:
        return self._gm.shape[1]

    def forward(self, llr_ch: Tensor) -> Tensor:
        if llr_ch.shape[-1] != self.n:
            raise ValueError(f"Last dimension must be of size n={self.n}.")
        llr = llr_ch.reshape(-1, self.n).to(self._dtype)
        if engine.runs(llr, self.t):  # bits out: no gradient to keep
            c_hat = engine.decode_osd(llr.detach(), self._gm.to(device=llr.device, dtype=torch.uint8),
                                      self.t)
        else:
            c_hat = self._decode(llr)
        return c_hat.reshape(llr_ch.shape)

    # -- the reference version -------------------------------------------------

    def _decode(self, llr: Tensor) -> Tensor:
        batch, k, n = llr.shape[0], self.k, self.n
        dev = llr.device
        llr = llr.clamp(-LLR_MAX, LLR_MAX)

        # 1. Most reliable first, then 2. the MRB and G systematic in it.
        order = llr.abs().argsort(dim=-1, descending=True, stable=True)
        gm = self._gm.to(dev).expand(batch, k, n).gather(2, order.unsqueeze(1).expand(-1, k, -1))
        gm, mrb_order = _most_reliable_basis(gm)
        order = order.gather(1, mrb_order)
        llr = llr.gather(1, order)

        # 3. Order 0: re-encode the hard decisions on the MRB.
        u = (llr[:, :k] > 0).to(gm.dtype)
        c0 = torch.remainder(u.unsqueeze(1) @ gm, 2)  # [b, 1, n]
        c_best = c0.squeeze(1)
        d_best = _distance(llr, c0).squeeze(1)

        # 4. Flip every pattern of 1..t information bits.
        for size in range(1, self.t + 1):
            patterns = torch.tensor(list(itertools.combinations(range(k), size)), device=dev)
            chunk = max(1, _CHUNK_ELEMENTS // (batch * n * size))
            for start in range(0, patterns.shape[0], chunk):
                flips = gm[:, patterns[start:start + chunk]].sum(dim=2)  # [b, p, n]
                cand = torch.remainder(flips + c0, 2)  # [b, p, n]
                d = _distance(llr, cand)
                d_min, idx = d.min(dim=1)
                better = d_min < d_best
                pick = cand[torch.arange(batch, device=dev), idx]
                c_best = torch.where(better.unsqueeze(1), pick, c_best)
                d_best = torch.where(better, d_min, d_best)

        return c_best.gather(1, order.argsort(dim=1)).to(self._dtype)


def _distance(llr: Tensor, c: Tensor) -> Tensor:
    """`mean_i log(1 + exp(llr_i (1 - 2 c_i)))` of candidates `c` `[b, p, n]`."""
    return torch.log1p(torch.exp(llr.unsqueeze(1) * (1.0 - 2.0 * c))).mean(dim=2)


def _most_reliable_basis(gm: Tensor) -> tuple[Tensor, Tensor]:
    """Gauss-Jordan elimination of `[b, k, n]` binary G, pivoting row i on its
    first nonzero column. Returns G with its columns reordered to
    `[pivots | the rest, in order]`, and that column order `[b, n]`."""
    batch, k, n = gm.shape
    rows = torch.arange(batch, device=gm.device)
    gm = gm.clone()
    pivots = torch.zeros(batch, k, dtype=torch.long, device=gm.device)
    for i in range(k):
        p = gm[:, i].argmax(dim=-1)  # the first one in row i
        pivots[:, i] = p
        col = gm[rows, :, p]  # [b, k]: the rows with a one in that column
        col[:, i] = 0
        gm = torch.remainder(gm + col.unsqueeze(-1) * gm[:, i:i + 1], 2)
    # The pivots first, in row order; the other columns after them, in order.
    rank = torch.arange(n, device=gm.device).expand(batch, n).clone()
    rank.scatter_(1, pivots, (torch.arange(k, device=gm.device) - k).expand(batch, k))
    order = rank.argsort(dim=1)
    return gm.gather(2, order.unsqueeze(1).expand(-1, k, -1)), order

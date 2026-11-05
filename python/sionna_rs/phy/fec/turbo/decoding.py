"""Iterative turbo decoding with two BCJR decoders.

Follows `TurboDecoder` in Sionna 2.2.1's `sionna/phy/fec/turbo/decoding.py`
(kind b; Berrou, Glavieux, Thitimajshima, 1993). The work is done by
`BCJRDecoder` and so, without gradients, by its Rust engine; this file
depunctures, splits the streams and passes the extrinsic information.

Each iteration, with channel logits `y1 = (x, z)` for the first constituent
code and `y2 = (pi(x), z')` for the second:

```text
    L1 = BCJR(y1, a priori L1e)        Le = L1 - x - L1e       (extrinsic)
    L2e = clip(pi(Le))
    L2 = BCJR(y2, a priori L2e)        Le = L2 - L2e - pi(x)
    L1e = clip(pi^-1(Le))
```

with `clip` to +-20 and zero a priori for the tail inputs. The output is
`pi^-1(L2)`, as bits with `hard_out`.
"""

import torch
from torch import Tensor, nn

from sionna_rs.phy.fec.conv.decoding import BCJRDecoder
from sionna_rs.phy.fec.conv.utils import Trellis
from sionna_rs.phy.fec.turbo.encoding import _constituent, _interleaver
from sionna_rs.phy.fec.turbo.utils import TurboTermination, puncture_mask, puncture_pattern

__all__ = ["TurboDecoder"]

LLR_MAX = 20.0  # the extrinsic logits are clipped to +-LLR_MAX, as in Sionna


class TurboDecoder(nn.Module):
    """Decodes `[..., n]` channel logits into `[..., k]` bits or logits.

    :param encoder: a `TurboEncoder` to take the code and interleaver from;
        or give them with `gen_poly` / `constraint_length`, `rate`,
        `interleaver` and `terminate`.
    :param num_iter: turbo iterations, each two BCJR runs.
    :param hard_out: return bits rather than logits.
    :param algorithm: the BCJR flavour, `"map"`, `"log"` or `"maxlog"`.
    """

    def __init__(self, encoder=None, gen_poly=None, rate: float = 1 / 3,
                 constraint_length: int | None = None, interleaver: str = "3GPP",
                 terminate: bool = False, num_iter: int = 6, hard_out: bool = True,
                 algorithm: str = "map", dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None):
        super().__init__()
        if encoder is not None:
            self.gen_poly, self._rate = encoder.gen_poly, encoder._rate
            self.terminate = encoder.terminate
            self.internal_interleaver = encoder.internal_interleaver
        else:
            self.gen_poly = _constituent(gen_poly, constraint_length)
            if rate not in (1 / 2, 1 / 3):
                raise ValueError("rate must be 1/3 or 1/2.")
            if not isinstance(terminate, bool):
                raise TypeError("terminate must be bool.")
            self._rate, self.terminate = rate, terminate
            self.internal_interleaver = _interleaver(interleaver)
        if not isinstance(hard_out, bool):
            raise TypeError("hard_out must be bool.")
        self.num_iter = num_iter
        self.hard_out = hard_out
        self.punct_pattern = puncture_pattern(self._rate, 1 / 2, device=device)
        self._bcjr = BCJRDecoder(gen_poly=self.gen_poly, rsc=True, hard_out=False,
                                 terminate=self.terminate, algorithm=algorithm, dtype=dtype,
                                 device=device)
        self.trellis: Trellis = self._bcjr.trellis
        self.mu = self.trellis.mu
        term = TurboTermination(self.mu + 1) if self.terminate else None
        self.turbo_term = term
        self._num_term_bits = 3 * term.get_num_term_syms() if term else 0
        self._dtype = dtype
        self._k = self._n = None

    @property
    def coderate(self) -> float:
        return self._rate

    @property
    def k(self) -> int | None:
        return self._k

    @property
    def n(self) -> int | None:
        return self._n

    def _sizes(self, n: int) -> int:
        """Check `n` and return the number of turbo times it depunctures to."""
        if self._rate == 1 / 2 and n % 2 != 0:
            raise ValueError("Codeword length should be a multiple of 2.")
        turbo_n = int(n * self._rate * 3)
        if (turbo_n - self._num_term_bits) % 3 != 0 or turbo_n <= self._num_term_bits:
            raise ValueError("Invalid codeword length for a terminated Turbo code.")
        self._n, self._k = n, (turbo_n - self._num_term_bits) // 3
        return turbo_n // 3

    def forward(self, llr_ch: Tensor) -> Tensor:
        n = llr_ch.shape[-1]
        num_times = self._sizes(n)
        k, dev = self._k, llr_ch.device
        y = llr_ch.reshape(-1, n).to(self._dtype)
        batch = y.shape[0]

        # Depuncture: zeros (no information) where bits were not sent.
        mask = puncture_mask(self.punct_pattern.to(dev), num_times)
        if int(mask.sum()) != n:
            raise ValueError("Invalid codeword length for the puncturing pattern.")
        full = y.new_zeros(batch, 3 * num_times)
        full[:, mask] = y
        streams = full.reshape(batch, num_times, 3)
        x, z1, z2 = streams[:, :k].unbind(-1)

        # The interleaver as a permutation, applied by indexing.
        perm = self.internal_interleaver(torch.arange(k, device=dev).unsqueeze(0)).squeeze(0)
        inv = torch.argsort(perm)
        x2 = x[:, perm]
        y1 = torch.stack([x, z1], dim=-1).reshape(batch, 2 * k)
        y2 = torch.stack([x2, z2], dim=-1).reshape(batch, 2 * k)
        if self.terminate:
            tail1, tail2 = self.turbo_term.term_bits_turbo2conv(streams[:, k:].reshape(batch, -1))
            y1, y2 = torch.cat([y1, tail1], dim=-1), torch.cat([y2, tail2], dim=-1)

        num_syms = k + (self.mu if self.terminate else 0)
        tail_info = y.new_zeros(batch, num_syms - k)
        l1e = y.new_zeros(batch, num_syms)
        l2 = torch.zeros_like(x)
        for _ in range(self.num_iter):
            l1 = self._bcjr(y1, llr_a=l1e)[:, :k]
            extrinsic = l1 - x - l1e[:, :k]
            l2e = torch.cat([extrinsic[:, perm], tail_info], dim=-1).clamp(-LLR_MAX, LLR_MAX)
            l2 = self._bcjr(y2, llr_a=l2e)[:, :k]
            extrinsic = l2 - l2e[:, :k] - x2
            l1e = torch.cat([extrinsic[:, inv].clamp(-LLR_MAX, LLR_MAX), tail_info], dim=-1)

        out = l2[:, inv]
        if self.hard_out:
            out = (out > 0.0).to(self._dtype)
        return out.reshape(*llr_ch.shape[:-1], k)

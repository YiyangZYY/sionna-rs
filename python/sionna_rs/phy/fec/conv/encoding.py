"""Rate-1/n convolutional encoding, optionally recursive systematic and terminated.

Follows `ConvEncoder` in Sionna 2.2.1's `sionna/phy/fec/conv/encoding.py`
(kind b). Two paths:
- the Rust engine (`sionna_rs._ops.phy.fec.conv`), on CPU in single or double
  precision;
- the reference version, in PyTorch: it walks the trellis one input bit at a
  time, across the whole batch at once.

With `terminate`, `mu` extra input bits drive the encoder back to the zero
state (zeros for a feed-forward code, the feedback bit for a recursive one),
which lowers the true rate to `k / (k + mu)` of the design rate.
"""

import torch
from torch import Tensor, nn

from sionna_rs._ops.phy.fec import conv as engine
from sionna_rs.phy.fec.conv.utils import Trellis, resolve_gen_poly

__all__ = ["ConvEncoder"]


class ConvEncoder(nn.Module):
    """Encodes `[..., k]` bits into `[..., n]` with `n = k / rate (+ mu / rate)`.

    :param gen_poly: generator polynomials as bit strings, e.g. `("101", "111")`;
        if `None`, the default code for `rate` and `constraint_length`.
    :param rate: 1/2 or 1/3, used when `gen_poly` is `None`.
    :param constraint_length: 3 to 8, used when `gen_poly` is `None`.
    :param rsc: recursive systematic, with the first polynomial as feedback.
    :param terminate: return the encoder to the zero state.
    :param dtype: dtype of the output.
    """

    def __init__(self, gen_poly=None, rate: float = 1 / 2, constraint_length: int = 3,
                 rsc: bool = False, terminate: bool = False, dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None):
        super().__init__()
        self.gen_poly = resolve_gen_poly(gen_poly, rate, constraint_length)
        self.rsc = rsc
        self.terminate = terminate
        self.trellis = Trellis(self.gen_poly, rsc=rsc, device=device)
        self._dtype = dtype
        self._k = None

    @property
    def mu(self) -> int:
        return self.trellis.mu

    @property
    def k(self) -> int | None:
        """Information bits per codeword, known after the first call."""
        return self._k

    @property
    def n(self) -> int | None:
        """Codeword bits, known after the first call."""
        if self._k is None:
            return None
        return (self._k + (self.mu if self.terminate else 0)) * self.trellis.conv_n

    @property
    def coderate(self) -> float:
        """The true rate; without termination it is the design rate `1 / n`."""
        design = 1.0 / self.trellis.conv_n
        if self.terminate and self._k is not None:
            return design * self._k / (self._k + self.mu)
        return design

    def forward(self, bits: Tensor) -> Tensor:
        self._k = bits.shape[-1]
        x = bits.reshape(-1, self._k).to(self._dtype)
        if self.trellis.device != bits.device:
            self.trellis.to(bits.device)
        if engine.runs(x):  # bits: no gradient to keep
            tr = self.trellis
            cw = engine.encode(x.detach(), tr.to_nodes, tr.op_by_fromnode, tr.conv_n,
                               self.mu if self.terminate else 0)
            return cw.reshape(*bits.shape[:-1], cw.shape[-1])
        trellis = self.trellis
        u = bits.reshape(-1, self._k).to(torch.int64)
        state = torch.zeros(u.shape[0], dtype=torch.int64, device=bits.device)
        # Output bit j of a symbol is bit (conv_n - 1 - j) of its integer.
        shifts = torch.arange(trellis.conv_n - 1, -1, -1, device=bits.device)

        def step(state: Tensor, inp: Tensor) -> tuple[Tensor, Tensor]:
            out = trellis.op_by_fromnode[state, inp].to(torch.int64)
            return trellis.to_nodes[state, inp].to(torch.int64), (out.unsqueeze(-1) >> shifts) & 1

        symbols = []
        for t in range(self._k):
            state, out = step(state, u[:, t])
            symbols.append(out)
        if self.terminate:
            feedback = torch.tensor([int(b) for b in self.gen_poly[0][1:]], device=bits.device)
            state_shifts = torch.arange(self.mu - 1, -1, -1, device=bits.device)
            for _ in range(self.mu):
                if self.rsc:
                    # Feed the feedback bit itself, so a zero is shifted in.
                    register = (state.unsqueeze(-1) >> state_shifts) & 1
                    inp = (register * feedback).sum(dim=-1) % 2
                else:
                    inp = torch.zeros_like(state)
                state, out = step(state, inp)
                symbols.append(out)
        cw = torch.stack(symbols, dim=1).reshape(*bits.shape[:-1], -1)
        return cw.to(self._dtype)

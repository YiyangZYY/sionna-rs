"""Turbo encoding: two recursive systematic convolutional encoders in parallel.

Follows `TurboEncoder` in Sionna 2.2.1's `sionna/phy/fec/turbo/encoding.py`
(kind b), the code of 3GPP TS 36.212 Sec. 5.1.3.2 by default (Berrou,
Glavieux, Thitimajshima, 1993). The work is done by `ConvEncoder` and so by
its Rust engine; this file only arranges the streams.

At each time t the turbo codeword carries `(x_t, z_t, z'_t)`: the systematic
bit, the parity of the first encoder on the message, and the parity of the
second encoder on the interleaved message. Rate 1/2 keeps the two parities
in turn. With `terminate`, the `2 mu` tail symbols of the two encoders follow,
packed three bits at a time (`TurboTermination`), and are punctured alike.

Unlike Sionna, `n` is the length of the codeword returned, tail included.
"""

import torch
from torch import Tensor, nn

from sionna_rs.phy.fec.conv.encoding import ConvEncoder
from sionna_rs.phy.fec.conv.utils import Trellis, resolve_gen_poly
from sionna_rs.phy.fec.interleaving import RandomInterleaver, Turbo3GPPInterleaver
from sionna_rs.phy.fec.turbo.utils import (TurboTermination, polynomial_selector,
                                           puncture_mask, puncture_pattern)

__all__ = ["TurboEncoder"]


def _constituent(gen_poly, constraint_length: int) -> tuple[str, str]:
    """The rate-1/2 constituent code: `gen_poly` checked, or the default."""
    if gen_poly is None:
        if constraint_length not in (3, 4, 5, 6):
            raise ValueError("Constraint length must be between 3 and 6.")
        return polynomial_selector(constraint_length)
    gen_poly = resolve_gen_poly(gen_poly)
    if len(gen_poly) != 2:
        raise ValueError("Generator polynomials need to be of rate-1/2.")
    return gen_poly


def _interleaver(interleaver_type: str) -> nn.Module:
    if interleaver_type == "3GPP":
        return Turbo3GPPInterleaver()
    if interleaver_type == "random":
        return RandomInterleaver(keep_batch_constant=True, keep_state=True, axis=-1)
    raise ValueError("Invalid interleaver_type.")


class TurboEncoder(nn.Module):
    """Encodes `[..., k]` bits into `[..., n]` turbo codeword bits.

    :param gen_poly: the two polynomials of the constituent RSC code (the
        first is the feedback); if `None`, the default for `constraint_length`.
    :param constraint_length: 3 to 6, used when `gen_poly` is `None`.
    :param rate: 1/3, or 1/2 by puncturing.
    :param terminate: append the tails that return both encoders to state 0.
    :param interleaver_type: `"3GPP"` (QPP, `k <= 6144`) or `"random"`.
    """

    def __init__(self, gen_poly=None, constraint_length: int = 3, rate: float = 1 / 3,
                 terminate: bool = False, interleaver_type: str = "3GPP",
                 dtype: torch.dtype = torch.float32, device: torch.device | str | None = None):
        super().__init__()
        self.gen_poly = _constituent(gen_poly, constraint_length)
        if rate not in (1 / 2, 1 / 3):
            raise ValueError("Invalid coderate.")
        if not isinstance(terminate, bool):
            raise TypeError("terminate must be bool.")
        self._rate = rate
        self.terminate = terminate
        self.interleaver_type = interleaver_type
        self.internal_interleaver = _interleaver(interleaver_type)
        self.punct_pattern = puncture_pattern(rate, 1 / 2, device=device)
        self._conv = ConvEncoder(gen_poly=self.gen_poly, rsc=True, terminate=terminate,
                                 dtype=dtype, device=device)
        self.trellis: Trellis = self._conv.trellis
        self.turbo_term = TurboTermination(self.constraint_length) if terminate else None
        self._dtype = dtype
        self._k = self._n = None

    @property
    def constraint_length(self) -> int:
        return len(self.gen_poly[0])

    @property
    def k(self) -> int | None:
        """Information bits per codeword, known after the first call."""
        return self._k

    @property
    def n(self) -> int | None:
        """Codeword bits, tail included, known after the first call."""
        return self._n

    @property
    def coderate(self) -> float:
        """`k / n`; before the first call, the design rate."""
        return self._k / self._n if self._n else self._rate

    def forward(self, bits: Tensor) -> Tensor:
        k = bits.shape[-1]
        if self.interleaver_type == "3GPP" and k > 6144:
            raise ValueError("3GPP Turbo Codes define Interleavers only up to frame lengths "
                             "of 6144.")
        msg = bits.reshape(-1, k).to(self._dtype)
        cw1 = self._conv(msg)  # [b, 2 (k + mu)]: (x, z) per time, tail last
        cw2 = self._conv(self.internal_interleaver(msg))
        body = 2 * k
        streams = torch.stack([cw1[:, 0:body:2], cw1[:, 1:body:2], cw2[:, 1:body:2]], dim=-1)
        if self.terminate:
            tail = self.turbo_term.termbits_conv2turbo(cw1[:, body:], cw2[:, body:])
            streams = torch.cat([streams, tail.reshape(msg.shape[0], -1, 3)], dim=1)
        mask = puncture_mask(self.punct_pattern.to(bits.device), streams.shape[1])
        cw = streams.reshape(msg.shape[0], -1)[:, mask]
        self._k, self._n = k, cw.shape[-1]
        return cw.reshape(*bits.shape[:-1], self._n)

"""Discrete binary channels: memoryless, symmetric, Z and erasure.

Follows `sionna/phy/channel/discrete_channel.py` in Sionna 2.2.1 (kind a,
plain PyTorch). Each bit flips (or, for the erasure channel, is erased) with a
probability that may depend on its value: `pb = (p(0 -> 1), p(1 -> 0))`.

The errors are drawn with the Gumbel-softmax trick and rounded with a
straight-through estimator, so the output is differentiable with respect to
the input and to `pb`, as in Sionna; `temperature` sets how sharp the
relaxation is. Optionally the channel returns LLRs instead of bits,
`log(p(x = 1 | y) / p(x = 0 | y))`, clipped to `llr_max`.

Inputs are bits `{0, 1}` or, with `bipolar_input`, `{-1, 1}`. The erasure
channel marks an erasure as `-1` (or `0` for bipolar input).
"""

import torch
from torch import Tensor, nn

__all__ = ["BinaryMemorylessChannel", "BinarySymmetricChannel", "BinaryZChannel",
           "BinaryErasureChannel"]

_FLOAT = (torch.float32, torch.float64)
_SIGNED = (torch.int8, torch.int16, torch.int32, torch.int64)


class _StraightThroughRound(torch.autograd.Function):
    """Rounds to 0 or 1, and passes the gradient through unchanged."""

    @staticmethod
    def forward(ctx, x: Tensor) -> Tensor:
        return (x >= 0.5).to(x.dtype)

    @staticmethod
    def backward(ctx, grad: Tensor) -> Tensor:
        return grad


class _Xor(torch.autograd.Function):
    """`a XOR b` for bits, with the gradient passed to both inputs."""

    @staticmethod
    def forward(ctx, a: Tensor, b: Tensor) -> Tensor:
        return torch.remainder(a + b, 2) if not a.is_floating_point() else (a - b).abs()

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor, Tensor]:
        return grad, grad


class BinaryMemorylessChannel(nn.Module):
    """A binary channel whose flip probability depends on the transmitted bit.

    :param return_llrs: return LLRs instead of the received bits (needs a
        float input).
    :param bipolar_input: inputs are `{-1, 1}` rather than `{0, 1}`.
    :param llr_max: clipping value of the LLRs.
    :param dtype: real dtype of the probabilities and the error draws.
    :param generator: random generator for the error draws.

    Call with `(x, pb)`: `x` the bits, `pb` `(p(0 -> 1), p(1 -> 0))`, a pair of
    floats or a tensor `[..., 2]` broadcastable to `x`.
    """

    def __init__(self, return_llrs: bool = False, bipolar_input: bool = False,
                 llr_max: float = 100.0, dtype: torch.dtype = torch.float32,
                 generator: torch.Generator | None = None):
        super().__init__()
        if not isinstance(return_llrs, bool):
            raise TypeError("return_llrs must be bool")
        if not isinstance(bipolar_input, bool):
            raise TypeError("bipolar_input must be bool")
        if llr_max < 0.0:
            raise ValueError("llr_max must be non-negative")
        self.return_llrs = return_llrs
        self.bipolar_input = bipolar_input
        self.llr_max = float(llr_max)
        self.temperature = 0.1  # Sharpness of the Gumbel-softmax relaxation.
        self._dtype = dtype
        self._generator = generator

    def _check(self, x: Tensor, allow_unsigned: bool = True) -> None:
        if self.return_llrs and x.dtype not in _FLOAT:
            raise TypeError("LLR outputs need a float input")
        allowed = _FLOAT + _SIGNED + (() if self.bipolar_input or not allow_unsigned
                                      else (torch.uint8,))
        if x.dtype not in allowed:
            raise TypeError(f"unsupported input dtype {x.dtype}"
                            + (" (bipolar inputs must be signed)" if self.bipolar_input else ""))
        symbols = (-1, 1) if self.bipolar_input else (0, 1)
        if not bool(((x == symbols[0]) | (x == symbols[1])).all()):
            raise ValueError("the input must be binary, in {%d, %d}" % symbols)

    def _probability(self, p, device) -> Tensor:
        p = torch.as_tensor(p, dtype=self._dtype, device=device)
        return p.to(self._dtype).clamp(0.0, 1.0)

    def _sample_errors(self, pb: Tensor, shape) -> Tensor:
        """1 with probability `pb`: a straight-through Gumbel-softmax draw."""
        eps = 1e-9
        uniform = torch.rand((*shape, 2), dtype=self._dtype, device=pb.device,
                             generator=self._generator)
        gumbel = -torch.log(-torch.log(uniform + eps) + eps)
        p = torch.stack((pb, 1.0 - pb), dim=-1)
        p = p.reshape(*([1] * (gumbel.dim() - p.dim())), *p.shape).expand(gumbel.shape)
        soft = torch.softmax((torch.log(p + eps) + gumbel) / self.temperature, dim=-1)
        return _StraightThroughRound.apply(soft[..., 0])

    def forward(self, x: Tensor, pb) -> Tensor:
        self._check(x)
        if isinstance(pb, Tensor):
            if pb.dim() == 0 or pb.shape[-1] != 2:
                raise ValueError(f"the last axis of pb must have length 2, got {tuple(pb.shape)}")
            pb0, pb1 = pb[..., 0], pb[..., 1]
        else:
            if len(pb) != 2:
                raise ValueError("pb must hold exactly two probabilities")
            pb0, pb1 = pb
        pb0, pb1 = self._probability(pb0, x.device), self._probability(pb1, x.device)

        # The error of each bit, by its transmitted value.
        zero = -1 if self.bipolar_input else 0
        e = torch.where(x == zero, self._sample_errors(pb0, x.shape),
                        self._sample_errors(pb1, x.shape)).to(x.dtype)
        y = x * (1 - 2 * e) if self.bipolar_input else _Xor.apply(x, e)
        if not self.return_llrs:
            return y

        if not self.bipolar_input:
            y = 2 * y - 1
        eps = torch.finfo(pb0.dtype).eps
        pb0, pb1 = pb0.clamp(eps, 1.0 - eps), pb1.clamp(eps, 1.0 - eps)
        # The LLR of a received +1 and of a received -1 (signed so that y * llr
        # is right for both).
        llr_one = torch.log(1.0 - pb1) - torch.log(pb0)
        llr_minus_one = torch.log(1.0 - pb0) - torch.log(pb1)
        y = torch.where(y == 1, llr_one, llr_minus_one).to(y.dtype) * y
        return y.clamp(-self.llr_max, self.llr_max)


class BinarySymmetricChannel(BinaryMemorylessChannel):
    """Both bits flip with the same probability `pb` (a float or a tensor)."""

    def forward(self, x: Tensor, pb) -> Tensor:
        pb = torch.as_tensor(pb, dtype=self._dtype, device=x.device)
        return super().forward(x, torch.stack((pb, pb), dim=-1))


class BinaryZChannel(BinaryMemorylessChannel):
    """Only a 1 flips, with probability `pb`; a 0 always arrives intact."""

    def forward(self, x: Tensor, pb) -> Tensor:
        pb = torch.as_tensor(pb, dtype=self._dtype, device=x.device)
        return super().forward(x, torch.stack((torch.zeros_like(pb), pb), dim=-1))


class BinaryErasureChannel(BinaryMemorylessChannel):
    """Each bit is erased with probability `pb`.

    An erased bit comes out as `-1` (or `0` for bipolar input), or as an LLR
    of 0; a received bit as itself, or as an LLR of `+-llr_max`.
    """

    def forward(self, x: Tensor, pb) -> Tensor:
        self._check(x, allow_unsigned=False)
        erased = self._sample_errors(self._probability(pb, x.device), x.shape)
        if self.return_llrs:
            llr = (x if self.bipolar_input else 2 * x - 1) * self.llr_max
            return torch.where(erased == 1, torch.zeros_like(llr), llr)
        mark = 0 if self.bipolar_input else -1
        return torch.where(erased == 0, x, torch.full_like(x, mark))

"""Complex Additive White Gaussian Noise (AWGN) channel.

Follows `AWGN` in Sionna 2.2.1's `sionna/phy/channel/awgn.py` (kind a, plain
PyTorch): adds `n ~ CN(0, no)` to a complex tensor `x`.
"""

import torch
from torch import Tensor, nn


class AWGN(nn.Module):
    """Adds circularly symmetric complex Gaussian noise `CN(0, no)` to `x`.

    :param generator: the random generator, on `x`'s device; PyTorch's global
        one if None.

    Input: `(x, no)` where `x` is complex `[...]` and `no` is a scalar or
    broadcastable real noise variance tensor. Output: complex `[...]`.
    """

    def __init__(self, generator: torch.Generator | None = None):
        super().__init__()
        self.generator = generator

    def forward(self, x: Tensor, no: float | Tensor) -> Tensor:
        if not x.is_complex():
            raise ValueError(f"AWGN expects a complex tensor, got {x.dtype}")
        real_dtype = torch.float64 if x.dtype == torch.complex128 else torch.float32
        no_t = torch.as_tensor(no, dtype=real_dtype, device=x.device)
        std = (no_t * 0.5).clamp_min(0.0).sqrt()
        noise = torch.complex(
            torch.randn(x.shape, dtype=real_dtype, device=x.device, generator=self.generator) * std,
            torch.randn(x.shape, dtype=real_dtype, device=x.device, generator=self.generator) * std,
        )
        return x + noise

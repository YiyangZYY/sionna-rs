"""Encoding with a binary generator (or parity-check) matrix.

Follows `LinearEncoder` in Sionna 2.2.1's `sionna/phy/fec/linear/encoding.py`
(kind a, plain PyTorch): `c = u G (mod 2)`.
"""

import numpy as np
import torch
from torch import Tensor, nn

from sionna_rs.phy.fec.coding import pcm2gm

__all__ = ["LinearEncoder"]


class LinearEncoder(nn.Module):
    """Encodes `[..., k]` information bits into `[..., n]` codeword bits.

    :param enc_mat: binary generator matrix `[k, n]`, or with `is_pcm` a
        parity-check matrix `[n - k, n]` from which one is derived.
    :param dtype: dtype the matrix product is computed in.
    """

    def __init__(self, enc_mat, *, is_pcm: bool = False, dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None):
        super().__init__()
        if not isinstance(is_pcm, bool):
            raise TypeError("is_pcm must be bool.")
        enc_mat = np.asarray(enc_mat)
        if enc_mat.ndim != 2:
            raise ValueError("enc_mat must be 2-D array.")
        if not ((enc_mat == 0) | (enc_mat == 1)).all():
            raise ValueError("enc_mat is not binary.")
        gm = pcm2gm(enc_mat, verify_results=True) if is_pcm else enc_mat
        if gm.shape[0] > gm.shape[1]:
            raise ValueError("Invalid matrix dimensions.")
        self.register_buffer("_gm", torch.tensor(gm, dtype=dtype, device=device))

    @property
    def gm(self) -> Tensor:
        return self._gm

    @property
    def k(self) -> int:
        return self._gm.shape[0]

    @property
    def n(self) -> int:
        return self._gm.shape[1]

    @property
    def coderate(self) -> float:
        return self.k / self.n

    def forward(self, bits: Tensor) -> Tensor:
        if bits.shape[-1] != self.k:
            raise ValueError(f"Last dimension must be of size k={self.k}.")
        c = bits.to(self._gm.dtype) @ self._gm.to(bits.device)
        return torch.remainder(c, 2).to(bits.dtype)

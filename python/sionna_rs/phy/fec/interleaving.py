"""Interleavers and deinterleaver: RowColumn, Random, Turbo3GPP, Deinterleaver.

Follows `sionna/phy/fec/interleaving.py` in Sionna 2.2.1 (kind a, plain PyTorch).
"""

import math
from pathlib import Path
import random
import warnings

import numpy as np
import torch
from torch import Tensor, nn

__all__ = [
    "RowColumnInterleaver",
    "RandomInterleaver",
    "Turbo3GPPInterleaver",
    "Deinterleaver",
]

_TURBO_COEFFS_PATH = Path(__file__).parent / "data" / "turbo_coeffs.csv"


class RowColumnInterleaver(nn.Module):
    """Interleaves a sequence along `axis` via row/column transposition."""

    def __init__(
        self,
        row_depth: int,
        axis: int = -1,
        inverse: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(row_depth, int) or row_depth <= 0:
            raise ValueError("row_depth must be a positive int.")
        if not isinstance(axis, int):
            raise TypeError("axis must be int.")
        if not isinstance(inverse, bool):
            raise TypeError("inverse must be bool.")
        self._row_depth = row_depth
        self._axis = axis
        self._inverse = inverse
        self._perm_seq: Tensor | None = None
        self._perm_seq_inv: Tensor | None = None

    @property
    def axis(self) -> int:
        return self._axis

    @property
    def row_depth(self) -> int:
        return self._row_depth

    @property
    def perm_seq(self) -> Tensor | None:
        return self._perm_seq

    @property
    def perm_seq_inv(self) -> Tensor | None:
        return self._perm_seq_inv

    @property
    def keep_state(self) -> bool:
        return True

    @staticmethod
    def _generate_perm(n_seq: int, r_depth: int, device: torch.device) -> tuple[Tensor, Tensor]:
        n = int(math.ceil(n_seq / r_depth) * r_depth)
        nb_rows = n // r_depth
        ind = torch.arange(n, dtype=torch.int64, device=device)
        perm_filler = ind.reshape(nb_rows, -1).t().reshape(-1)
        perm = perm_filler[perm_filler < n_seq]
        perm_inv = torch.argsort(perm)
        return perm, perm_inv

    def forward(self, x: Tensor, *, inverse: bool | None = None) -> Tensor:
        axis = self._axis if self._axis >= 0 else x.ndim + self._axis
        if not (0 <= axis < x.ndim):
            raise ValueError("Axis does not match input shape.")
        if self._perm_seq is None or self._perm_seq.shape[0] != x.shape[axis]:
            self._perm_seq, self._perm_seq_inv = self._generate_perm(x.shape[axis], self._row_depth, x.device)
        use_inv = self._inverse if inverse is None else inverse
        perm = self._perm_seq_inv if use_inv else self._perm_seq
        if perm.device != x.device:
            perm = perm.to(x.device)
        return torch.index_select(x, axis, perm)


class RandomInterleaver(nn.Module):
    """Random permutation interleaver along `axis`."""

    def __init__(
        self,
        seed: int | None = None,
        keep_batch_constant: bool = True,
        inverse: bool = False,
        keep_state: bool = True,
        axis: int = -1,
    ) -> None:
        super().__init__()
        if not isinstance(keep_batch_constant, bool):
            raise TypeError("keep_batch_constant must be bool.")
        if not isinstance(axis, int):
            raise TypeError("axis must be int.")
        if not isinstance(inverse, bool):
            raise TypeError("inverse must be bool.")
        if not isinstance(keep_state, bool):
            raise TypeError("keep_state must be bool.")
        if seed is not None and not isinstance(seed, int):
            raise TypeError("seed must be int.")

        self._keep_batch_constant = keep_batch_constant
        self._axis = axis
        self._seed = seed if seed is not None else random.randint(0, 2**31 - 1)
        self._inverse = inverse
        self._keep_state = keep_state
        if not keep_state and inverse:
            warnings.warn(
                "keep_state=False with inverse=True generates a new random permutation per call.",
                UserWarning,
                stacklevel=2,
            )

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def axis(self) -> int:
        return self._axis

    @property
    def keep_state(self) -> bool:
        return self._keep_state

    @staticmethod
    def _generate_perm(
        seed: int,
        seq_len: int,
        batch_size: int,
        inverse: bool,
        device: torch.device,
    ) -> Tensor:
        # Match Sionna: draw rand on CPU so permutations are identical across CPU and CUDA.
        gen = torch.Generator(device="cpu").manual_seed(seed)
        rand_seq = torch.rand(batch_size, seq_len, generator=gen, dtype=torch.float32)
        perm = torch.argsort(rand_seq, dim=-1)
        if inverse:
            perm = torch.argsort(perm, dim=-1)
        return perm.to(device)

    def find_s_min(self, seed: int, seq_length: int, s_min_stop: int = 0) -> int:
        perm = self._generate_perm(seed, seq_length, 1, False, torch.device("cpu")).squeeze(0).numpy()
        s_min = seq_length
        for i in range(seq_length):
            for j in range(-s_min, s_min):
                if j == 0:
                    continue
                if 0 <= i + j < seq_length:
                    d = abs(int(perm[i]) - int(perm[i + j]))
                    if d <= abs(j):
                        s_min = min(s_min, abs(j))
                    if d < s_min and abs(j) < s_min:
                        s_min = min(s_min, d)
            if s_min <= s_min_stop:
                break
        return int(s_min)

    def forward(
        self,
        x: Tensor,
        *,
        seed: int | None = None,
        inverse: bool | None = None,
    ) -> Tensor:
        use_inv = self._inverse if inverse is None else inverse
        if seed is not None:
            use_seed = seed
        elif self._keep_state:
            use_seed = self._seed
        else:
            if use_inv:
                raise ValueError(
                    "Inverse interleaving with keep_state=False requires an explicit seed."
                )
            use_seed = random.randint(0, 2**31 - 1)

        axis = self._axis if self._axis >= 0 else x.ndim + self._axis
        if not (0 <= axis < x.ndim):
            raise ValueError("Axis does not match input shape.")

        batch_size = 1 if (self._keep_batch_constant or x.ndim == 1) else x.shape[0]
        perm = self._generate_perm(use_seed, x.shape[axis], batch_size, use_inv, x.device)

        if self._keep_batch_constant or x.ndim == 1:
            return torch.index_select(x, axis, perm.squeeze(0))
        if x.ndim == 2:
            return torch.gather(x, axis, perm)
        x_t = x.movedim(axis, 1)
        p_exp = perm.reshape(batch_size, x.shape[axis], *([1] * (x_t.ndim - 2))).expand_as(x_t)
        return torch.gather(x_t, 1, p_exp).movedim(1, axis)


class Turbo3GPPInterleaver(nn.Module):
    """3GPP TS 36.212 quadratic permutation polynomial (QPP) Turbo interleaver."""

    def __init__(self, inverse: bool = False, axis: int = -1) -> None:
        super().__init__()
        if not isinstance(axis, int):
            raise TypeError("axis must be int.")
        if not isinstance(inverse, bool):
            raise TypeError("inverse must be bool.")
        self._axis = axis
        self._inverse = inverse

        data = np.genfromtxt(_TURBO_COEFFS_PATH, delimiter=",", skip_header=1)
        self.coeffs_dict: dict[int, tuple[int, int]] = {
            int(row[1]): (int(row[2]), int(row[3])) for row in data
        }

    @property
    def axis(self) -> int:
        return self._axis

    @property
    def keep_state(self) -> bool:
        return True

    def _generate_perm(self, frame_size: int, inverse: bool, device: torch.device) -> Tensor:
        if frame_size >= 6145:
            raise ValueError("3GPP Turbo Interleaver is defined for block lengths up to 6144.")
        k = frame_size
        if k not in self.coeffs_dict:
            candidates = sorted(x for x in self.coeffs_dict if x >= k)
            if not candidates:
                raise ValueError("Input frame size too large for 3GPP Turbo Interleaver.")
            k = candidates[0]
        f1, f2 = self.coeffs_dict[k]
        seq = [(f1 * i + f2 * (i * i)) % k for i in range(k)]
        if frame_size < k:
            seq = [v for v in seq if v < frame_size]
        perm = torch.tensor(seq, dtype=torch.int64, device=device)
        return torch.argsort(perm) if inverse else perm

    def forward(self, x: Tensor, *, inverse: bool | None = None) -> Tensor:
        axis = self._axis if self._axis >= 0 else x.ndim + self._axis
        if not (0 <= axis < x.ndim):
            raise ValueError("Axis does not match input shape.")
        use_inv = self._inverse if inverse is None else inverse
        perm = self._generate_perm(x.shape[axis], use_inv, x.device)
        return torch.index_select(x, axis, perm)


class Deinterleaver(nn.Module):
    """Deinterleaver paired with a `RowColumnInterleaver`, `RandomInterleaver`,
    or `Turbo3GPPInterleaver`."""

    def __init__(
        self,
        interleaver: RandomInterleaver | RowColumnInterleaver | Turbo3GPPInterleaver,
    ) -> None:
        super().__init__()
        if not isinstance(interleaver, (RandomInterleaver, RowColumnInterleaver, Turbo3GPPInterleaver)):
            raise ValueError("interleaver is not a valid interleaver instance.")
        self._interleaver = interleaver
        if not interleaver.keep_state:
            warnings.warn(
                "Deinterleaver requires interleaver.keep_state=True or an explicit seed.",
                UserWarning,
                stacklevel=2,
            )

    @property
    def interleaver(self) -> RandomInterleaver | RowColumnInterleaver | Turbo3GPPInterleaver:
        return self._interleaver

    def forward(self, x: Tensor, *, seed: int | None = None) -> Tensor:
        if isinstance(self._interleaver, RandomInterleaver):
            return self._interleaver(x, seed=seed, inverse=True).to(x.dtype)
        return self._interleaver(x, inverse=True).to(x.dtype)

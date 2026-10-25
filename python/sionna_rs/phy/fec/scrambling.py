"""Bit/LLR scrambling and 5G NR 38.211 Gold-sequence scrambling.

Follows `sionna/phy/fec/scrambling.py` and `generate_prng_seq` in
`sionna/phy/nr/utils.py` in Sionna 2.2.1 (kind a, plain PyTorch).
"""

from collections.abc import Sequence
import random
import warnings

import numpy as np
import torch
from torch import Tensor, nn

__all__ = ["generate_prng_seq", "Scrambler", "TB5GScrambler", "Descrambler"]


def generate_prng_seq(length: int, c_init: int) -> np.ndarray:
    """3GPP TS 38.211 Sec. 5.2.1 length-31 Gold pseudo-random sequence `[length]`."""
    if length % 1 != 0 or int(length) <= 0:
        raise ValueError("length must be a positive integer.")
    length = int(length)
    if c_init % 1 != 0 or not (0 <= int(c_init) < 2**31):
        raise ValueError("c_init must be an integer in [0, 2^31 - 1].")
    c_init = int(c_init)

    n_seq = 31
    n_c = 1600
    total = length + n_c

    x1 = np.zeros(total + n_seq, dtype=np.uint8)
    x2 = np.zeros(total + n_seq, dtype=np.uint8)
    x1[0] = 1
    for i in range(n_seq):
        x2[i] = (c_init >> i) & 1

    for idx in range(total):
        x1[idx + 31] = x1[idx + 3] ^ x1[idx]
        x2[idx + 31] = x2[idx + 3] ^ x2[idx + 2] ^ x2[idx + 1] ^ x2[idx]

    return (x1[n_c : n_c + length] ^ x2[n_c : n_c + length]).astype(np.float64)


class Scrambler(nn.Module):
    """Randomly (or with an explicit binary sequence) flips bits or LLR signs."""

    def __init__(
        self,
        seed: int | None = None,
        keep_batch_constant: bool = False,
        binary: bool = True,
        sequence: Tensor | None = None,
        keep_state: bool = True,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(keep_batch_constant, bool):
            raise TypeError("keep_batch_constant must be bool.")
        if not isinstance(binary, bool):
            raise TypeError("binary must be bool.")
        if not isinstance(keep_state, bool):
            raise TypeError("keep_state must be bool.")

        self._keep_batch_constant = keep_batch_constant
        self._binary = binary
        self._keep_state = keep_state
        self._dtype = dtype
        self._device = torch.device(device) if device is not None else None

        if seed is not None:
            if sequence is not None:
                warnings.warn("Explicit scrambling sequence provided; seed will be ignored.", UserWarning, stacklevel=2)
            if not isinstance(seed, int):
                raise TypeError("seed must be int.")
            self._seed = seed
        else:
            self._seed = random.randint(0, 2**31 - 1)

        if sequence is not None:
            seq = torch.as_tensor(sequence, dtype=dtype, device=self._device)
            if not torch.all((seq == 0) | (seq == 1)):
                raise ValueError("Scrambling sequence must be binary.")
            self.register_buffer("_sequence", seq, persistent=False)
        else:
            self._sequence = None

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def keep_state(self) -> bool:
        return self._keep_state

    @property
    def sequence(self) -> Tensor | None:
        return self._sequence

    def _generate_scrambling(self, shape: torch.Size, seed: int, dtype: torch.dtype, device: torch.device) -> Tensor:
        gen = torch.Generator(device=device).manual_seed(seed)
        if self._keep_batch_constant:
            seq = torch.randint(0, 2, shape[1:], generator=gen, device=device, dtype=torch.int32).unsqueeze(0)
        else:
            seq = torch.randint(0, 2, shape, generator=gen, device=device, dtype=torch.int32)
        return seq.to(dtype)

    def forward(self, x: Tensor, seed: int | None = None, binary: bool | None = None) -> Tensor:
        if binary is None:
            binary = self._binary
        elif not isinstance(binary, bool):
            raise TypeError("binary must be bool.")

        in_dtype = x.dtype
        work_dtype = x.dtype if x.is_floating_point() else self._dtype
        xf = x.to(work_dtype)

        if self._sequence is not None:
            seq = self._sequence.to(dtype=work_dtype, device=x.device)
        else:
            if seed is not None:
                use_seed = seed
            elif self._keep_state:
                use_seed = self._seed
            else:
                use_seed = random.randint(0, 2**31 - 1)
            seq = self._generate_scrambling(x.shape, use_seed, work_dtype, x.device)

        if binary:
            out = torch.abs(xf - seq)
        else:
            out = xf * (-2.0 * seq + 1.0)
        return out.to(in_dtype)


class TB5GScrambler(nn.Module):
    """5G NR PUSCH/PDSCH Gold-sequence scrambler (3GPP TS 38.211 Sec. 6.3.1.1 & 7.3.1.1)."""

    def __init__(
        self,
        n_rnti: int | Sequence[int] = 1,
        n_id: int | Sequence[int] = 1,
        binary: bool = True,
        channel_type: str = "PUSCH",
        codeword_index: int = 0,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(binary, bool):
            raise TypeError("binary must be bool.")
        if channel_type not in ("PDSCH", "PUSCH"):
            raise ValueError("channel_type must be 'PUSCH' or 'PDSCH'.")
        if codeword_index not in (0, 1):
            raise ValueError("codeword_index must be 0 or 1.")

        self._binary = binary
        self._dtype = dtype
        self._device = torch.device(device) if device is not None else None

        if isinstance(n_rnti, (list, tuple)):
            if not isinstance(n_id, (list, tuple)) or len(n_rnti) != len(n_id):
                raise ValueError("n_rnti and n_id must be sequences of equal length.")
            self._multi_stream = True
            rntis, nids = list(n_rnti), list(n_id)
        else:
            self._multi_stream = False
            rntis, nids = [n_rnti], [n_id]

        self._c_init: list[int] = []
        for nr, ni in zip(rntis, nids):
            if nr % 1 != 0 or not (0 <= int(nr) < 2**16):
                raise ValueError("n_rnti must be an integer in [0, 65535].")
            if ni % 1 != 0 or not (0 <= int(ni) < 2**10):
                raise ValueError("n_id must be an integer in [0, 1023].")
            nr, ni = int(nr), int(ni)
            if channel_type == "PUSCH":
                self._c_init.append(nr * 2**15 + ni)
            else:
                self._c_init.append(nr * 2**15 + codeword_index * 2**14 + ni)

        self._seq_len: int | None = None
        self._sequence: Tensor | None = None

    @property
    def keep_state(self) -> bool:
        return True

    def _build_sequence(self, length: int, ndim: int, dtype: torch.dtype, device: torch.device) -> Tensor:
        seqs = [torch.tensor(generate_prng_seq(length, c), dtype=dtype, device=device) for c in self._c_init]
        if self._multi_stream:
            seq = torch.stack(seqs, dim=0)  # [num_streams, length]
            while seq.ndim < ndim:
                seq = seq.unsqueeze(0)
        else:
            seq = seqs[0]
            while seq.ndim < ndim:
                seq = seq.unsqueeze(0)
        return seq

    def forward(self, x: Tensor, binary: bool | None = None) -> Tensor:
        if binary is None:
            binary = self._binary
        elif not isinstance(binary, bool):
            raise TypeError("binary must be bool.")

        if self._multi_stream and x.shape[-2] != len(self._c_init):
            raise ValueError("Dimension of axis=-2 must equal len(n_rnti).")

        in_dtype = x.dtype
        work_dtype = x.dtype if x.is_floating_point() else self._dtype
        length = x.shape[-1]

        if (
            self._sequence is None
            or self._seq_len != length
            or self._sequence.ndim != x.ndim
            or self._sequence.device != x.device
            or self._sequence.dtype != work_dtype
        ):
            self._sequence = self._build_sequence(length, x.ndim, work_dtype, x.device)
            self._seq_len = length

        xf = x.to(work_dtype)
        if binary:
            out = torch.abs(xf - self._sequence)
        else:
            out = xf * (-2.0 * self._sequence + 1.0)
        return out.to(in_dtype)


class Descrambler(nn.Module):
    """Descrambler paired with a `Scrambler` or `TB5GScrambler`."""

    def __init__(
        self,
        scrambler: Scrambler | TB5GScrambler,
        binary: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(scrambler, (Scrambler, TB5GScrambler)):
            raise TypeError("scrambler must be an instance of Scrambler or TB5GScrambler.")
        if not isinstance(binary, bool):
            raise TypeError("binary must be bool.")
        self._scrambler = scrambler
        self._binary = binary
        if not scrambler.keep_state:
            warnings.warn(
                "Scrambler has keep_state=False; pass an explicit seed to both calls.",
                UserWarning,
                stacklevel=2,
            )

    @property
    def scrambler(self) -> Scrambler | TB5GScrambler:
        return self._scrambler

    def forward(self, x: Tensor, seed: int | None = None) -> Tensor:
        if isinstance(self._scrambler, Scrambler):
            s = seed if seed is not None else self._scrambler.seed
            return self._scrambler(x, seed=s, binary=self._binary)
        return self._scrambler(x, binary=self._binary)

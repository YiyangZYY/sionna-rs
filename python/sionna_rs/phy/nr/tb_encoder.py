"""5G NR transport block encoding.

Follows `sionna/phy/nr/tb_encoder.py` in Sionna 2.2.1 (kind a, plain PyTorch
composing our CRC, 5G LDPC encoder, and 5G TB scrambler) and 3GPP TS 38.212 /
TS 38.214.
"""

from typing import Union

import numpy as np
import torch
from torch import Tensor, nn

from sionna_rs.phy.fec.crc import CRCEncoder
from sionna_rs.phy.fec.ldpc import LDPC5GEncoder
from sionna_rs.phy.fec.ldpc.encoding import output_interleaver
from sionna_rs.phy.fec.scrambling import TB5GScrambler
from sionna_rs.phy.nr.utils import calculate_tb_size

__all__ = ["TBEncoder"]


class TBEncoder(nn.Module):
    """5G NR transport block (TB) encoder (3GPP TS 38.212 / TS 38.214)."""

    def __init__(
        self,
        target_tb_size: int,
        num_coded_bits: int,
        target_coderate: float,
        num_bits_per_symbol: int,
        num_layers: int = 1,
        n_rnti: Union[int, list[int]] = 1,
        n_id: Union[int, list[int]] = 1,
        channel_type: str = "PUSCH",
        codeword_index: int = 0,
        use_scrambler: bool = True,
        verbose: bool = False,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(use_scrambler, bool):
            raise TypeError("use_scrambler must be bool")
        if not isinstance(verbose, bool):
            raise TypeError("verbose must be bool")
        if channel_type not in ("PDSCH", "PUSCH"):
            raise ValueError("channel_type must be 'PDSCH' or 'PUSCH'")
        if not (0.0 < target_coderate <= 948 / 1024):
            raise ValueError("target_coderate must be in (0, 948/1024]")
        if channel_type == "PUSCH" and codeword_index != 0:
            raise ValueError("codeword_index must be 0 for 'PUSCH'")
        if channel_type == "PDSCH" and codeword_index not in (0, 1):
            raise ValueError("codeword_index must be 0 or 1")

        self._use_scrambler = use_scrambler
        self._verbose = verbose
        self._channel_type = channel_type
        self._target_tb_size = int(target_tb_size)
        self._num_coded_bits = int(num_coded_bits)
        self._target_coderate = float(target_coderate)
        self._num_bits_per_symbol = int(num_bits_per_symbol)
        self._num_layers = int(num_layers)
        self._codeword_index = int(codeword_index)

        if isinstance(n_rnti, (list, tuple)):
            if not isinstance(n_id, (list, tuple)) or len(n_rnti) != len(n_id):
                raise ValueError("n_id must be a list/tuple of the same length as n_rnti")
            self._n_rnti = [int(v) for v in n_rnti]
            self._n_id = [int(v) for v in n_id]
        else:
            self._n_rnti = [int(n_rnti)]
            self._n_id = [int(n_id)]
        self._num_tx = len(self._n_id)

        tb_size, cb_size, num_cb, tb_crc_len, cb_crc_len, cw_lengths = calculate_tb_size(
            target_tb_size=self._target_tb_size,
            num_coded_bits=self._num_coded_bits,
            target_coderate=self._target_coderate,
            modulation_order=self._num_bits_per_symbol,
            num_layers=self._num_layers,
            verbose=verbose,
        )
        self._tb_size = int(tb_size.item())
        self._cb_size = int(cb_size.item())
        self._num_cbs = int(num_cb.item())
        self._tb_crc_length = int(tb_crc_len.item())
        self._cb_crc_length = int(cb_crc_len.item())
        self._cw_lengths = cw_lengths.cpu().numpy().flatten()
        self._cw_lengths_sum = int(np.sum(self._cw_lengths))
        self._cw_lengths_max = int(np.max(self._cw_lengths))
        self._cw_lengths_min = int(np.min(self._cw_lengths))

        if self._tb_size > self._tb_crc_length + self._cw_lengths_sum:
            raise ValueError("Invalid TB parameters")

        self._k_padding = self._tb_size - self._target_tb_size
        self._coderate = self._tb_size / self._num_coded_bits

        tb_crc_poly = "CRC16" if self._tb_crc_length == 16 else "CRC24A"
        self._tb_crc_encoder = CRCEncoder(tb_crc_poly, k=self._tb_size, device=device)
        if self._cb_crc_length == 24:
            self._cb_crc_encoder: CRCEncoder | None = CRCEncoder(
                "CRC24B", k=self._cb_size - self._cb_crc_length, device=device
            )
        else:
            self._cb_crc_encoder = None

        if self._use_scrambler:
            self._scrambler: TB5GScrambler | None = TB5GScrambler(
                n_rnti=self._n_rnti,
                n_id=self._n_id,
                binary=True,
                channel_type=channel_type,
                codeword_index=codeword_index,
                device=device,
            )
        else:
            self._scrambler = None

        self._encoder = LDPC5GEncoder(
            self._cb_size,
            self._cw_lengths_max,
            num_bits_per_symbol=None,
            device=device,
        )

        perm_short = output_interleaver(self._cw_lengths_min, self._num_bits_per_symbol).numpy()
        perm_long = output_interleaver(self._cw_lengths_max, self._num_bits_per_symbol).numpy()

        perm_parts: list[np.ndarray] = []
        punc_parts: list[np.ndarray] = []
        pos = 0
        for length in self._cw_lengths:
            length_val = int(length)
            if length_val == 0:
                continue
            if length_val == self._cw_lengths_min:
                perm_parts.append(perm_short + pos)
                if self._cw_lengths_min < self._cw_lengths_max:
                    punc_parts.append(np.arange(pos + self._cw_lengths_min, pos + self._cw_lengths_max))
                pos += self._cw_lengths_max
            elif length_val == self._cw_lengths_max:
                perm_parts.append(perm_long + pos)
                pos += length_val
            else:
                raise ValueError("Invalid cw_lengths")

        perm_seq = np.concatenate(perm_parts + punc_parts).astype(np.int64)
        perm_t = torch.tensor(perm_seq, dtype=torch.long, device=device)
        self.register_buffer("_output_perm", perm_t)
        self.register_buffer("_output_perm_inv", torch.argsort(perm_t))

    @property
    def tb_size(self) -> int:
        return self._tb_size

    @property
    def k(self) -> int:
        return self._target_tb_size

    @property
    def k_padding(self) -> int:
        return self._k_padding

    @property
    def n(self) -> int:
        return self._num_coded_bits

    @property
    def num_cbs(self) -> int:
        return self._num_cbs

    @property
    def coderate(self) -> float:
        return self._coderate

    @property
    def ldpc_encoder(self) -> LDPC5GEncoder:
        return self._encoder

    @property
    def scrambler(self) -> TB5GScrambler | None:
        return self._scrambler

    @property
    def tb_crc_encoder(self) -> CRCEncoder:
        return self._tb_crc_encoder

    @property
    def cb_crc_encoder(self) -> CRCEncoder | None:
        return self._cb_crc_encoder

    @property
    def num_tx(self) -> int:
        return self._num_tx

    @property
    def cw_lengths(self) -> np.ndarray:
        return self._cw_lengths

    @property
    def cw_lengths_sum(self) -> int:
        return self._cw_lengths_sum

    @property
    def cw_lengths_max(self) -> int:
        return self._cw_lengths_max

    @property
    def output_perm_inv(self) -> Tensor:
        return self._output_perm_inv

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.shape[-1] != self.k:
            raise ValueError(f"Expected last dimension {self.k}, got {inputs.shape[-1]}")
        input_shape = list(inputs.shape)
        out_dtype = inputs.dtype
        u = inputs

        if self._k_padding > 0:
            pad = torch.zeros((*u.shape[:-1], self._k_padding), dtype=u.dtype, device=u.device)
            u = torch.cat([u, pad], dim=-1)
        elif self._k_padding < 0:
            u = u[..., :self._tb_size]

        u_crc = self._tb_crc_encoder(u)
        u_cb = u_crc.reshape(-1, self._num_tx, self._num_cbs, self._cb_size - self._cb_crc_length)
        u_cb_crc = self._cb_crc_encoder(u_cb) if self._cb_crc_encoder is not None else u_cb

        c_cb = self._encoder(u_cb_crc)
        c = c_cb.reshape(-1, self._num_tx, self._num_cbs * self._cw_lengths_max)
        c = torch.index_select(c, -1, self._output_perm.to(c.device))
        c = c[..., :self._cw_lengths_sum]
        if self._scrambler is not None:
            c = self._scrambler(c)

        output_shape = input_shape.copy()
        output_shape[-1] = self._cw_lengths_sum
        return c.to(out_dtype).reshape(output_shape)

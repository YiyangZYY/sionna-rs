"""5G NR transport block decoding.

Follows `sionna/phy/nr/tb_decoder.py` in Sionna 2.2.1 (kind a, plain PyTorch
composing our Descrambler, Rust/CUDA LDPC5GDecoder, and CRCDecoder) and
3GPP TS 38.212 / TS 38.214.
"""

from collections.abc import Callable
from typing import Union

import torch
from torch import Tensor, nn

from sionna_rs.phy.fec.crc import CRCDecoder
from sionna_rs.phy.fec.ldpc import LDPC5GDecoder
from sionna_rs.phy.fec.scrambling import Descrambler
from sionna_rs.phy.nr.tb_encoder import TBEncoder

__all__ = ["TBDecoder"]


class TBDecoder(nn.Module):
    """5G NR transport block (TB) decoder (3GPP TS 38.212 / TS 38.214)."""

    def __init__(
        self,
        encoder: TBEncoder,
        num_bp_iter: int = 20,
        cn_update: Union[str, Callable] = "boxplus-phi",
        vn_update: Union[str, Callable] = "sum",
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(encoder, TBEncoder):
            raise TypeError("encoder must be TBEncoder")
        self._tb_encoder = encoder
        self._num_cbs = encoder.num_cbs

        self._decoder = LDPC5GDecoder(
            encoder=encoder.ldpc_encoder,
            cn_update=cn_update,
            vn_update=vn_update,
            hard_out=True,
            return_infobits=True,
            num_iter=num_bp_iter,
            device=device,
        )
        self._descrambler = (
            Descrambler(encoder.scrambler, binary=False)
            if encoder.scrambler is not None
            else None
        )
        self._tb_crc_decoder = CRCDecoder(encoder.tb_crc_encoder)
        self._cb_crc_decoder = (
            CRCDecoder(encoder.cb_crc_encoder)
            if encoder.cb_crc_encoder is not None
            else None
        )
        self.register_buffer("_output_perm_inv", encoder.output_perm_inv.to(device))

    @property
    def tb_size(self) -> int:
        return self._tb_encoder.tb_size

    @property
    def k(self) -> int:
        return self._tb_encoder.tb_size

    @property
    def n(self) -> int:
        return self._tb_encoder.n

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        if inputs.shape[-1] != self.n:
            raise ValueError(f"Expected input length {self.n}, got {inputs.shape[-1]}")
        input_shape = list(inputs.shape)
        out_dtype = inputs.dtype

        llr_ch = inputs.reshape(-1, self._tb_encoder.num_tx, self._tb_encoder.n)
        llr_scr = self._descrambler(llr_ch) if self._descrambler is not None else llr_ch

        num_fillers = (
            self._tb_encoder.ldpc_encoder.n * self._tb_encoder.num_cbs
            - self._tb_encoder.cw_lengths_sum
        )
        if num_fillers > 0:
            fillers = torch.zeros(
                (*llr_scr.shape[:-1], num_fillers), dtype=llr_scr.dtype, device=llr_scr.device
            )
            llr_int = torch.cat([llr_scr, fillers], dim=-1)
        else:
            llr_int = llr_scr
        llr_int = torch.index_select(llr_int, -1, self._output_perm_inv.to(llr_int.device))

        llr_cb = llr_int.reshape(
            -1, self._tb_encoder.num_tx, self._num_cbs, self._tb_encoder.ldpc_encoder.n
        )
        u_hat_cb = self._decoder(llr_cb)
        if self._cb_crc_decoder is not None:
            u_hat_cb_crc, _ = self._cb_crc_decoder(u_hat_cb)
        else:
            u_hat_cb_crc = u_hat_cb

        u_hat_tb = u_hat_cb_crc.reshape(
            -1,
            self._tb_encoder.num_tx,
            self.tb_size + self._tb_encoder.tb_crc_encoder.crc_length,
        )
        u_hat, tb_crc_status = self._tb_crc_decoder(u_hat_tb)

        output_shape = input_shape.copy()
        output_shape[-1] = self.tb_size
        u_hat = u_hat.reshape(output_shape)

        crc_shape = input_shape.copy()
        crc_shape[-1] = 1
        tb_crc_status = tb_crc_status.reshape(crc_shape).squeeze(-1).bool()

        if self._tb_encoder.k_padding > 0:
            u_hat = u_hat[..., :-self._tb_encoder.k_padding]
        elif self._tb_encoder.k_padding < 0:
            pad = torch.zeros(
                (*u_hat.shape[:-1], -self._tb_encoder.k_padding),
                dtype=u_hat.dtype,
                device=u_hat.device,
            )
            u_hat = torch.cat([u_hat, pad], dim=-1)

        return u_hat.to(out_dtype), tb_crc_status

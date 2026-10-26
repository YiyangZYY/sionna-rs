"""5G NR PUSCH receiver.

Follows `sionna/phy/nr/pusch_receiver.py` in Sionna 2.2.1 (kind a, plain PyTorch
composing our OFDM demodulator, PUSCH channel estimator, MIMO detector, layer
demapper, and TB decoder).
"""

from typing import Union

import numpy as np
import torch
from torch import Tensor, nn

from sionna_rs.phy.channel import time_to_ofdm_channel
from sionna_rs.phy.mimo import StreamManagement
from sionna_rs.phy.nr.layer_mapping import LayerDemapper
from sionna_rs.phy.nr.pusch_channel_estimation import PUSCHLSChannelEstimator
from sionna_rs.phy.nr.pusch_transmitter import PUSCHTransmitter, _resolve_dtypes
from sionna_rs.phy.nr.tb_decoder import TBDecoder
from sionna_rs.phy.ofdm import LinearDetector, OFDMDemodulator, ResourceGrid

__all__ = ["PUSCHReceiver"]


class PUSCHReceiver(nn.Module):
    """Full 5G NR PUSCH receiver supporting frequency/time input and perfect or estimated CSI."""

    def __init__(
        self,
        pusch_transmitter: PUSCHTransmitter,
        channel_estimator=None,
        mimo_detector=None,
        tb_decoder: TBDecoder | None = None,
        return_tb_crc_status: bool = False,
        stream_management: StreamManagement | None = None,
        input_domain: str = "freq",
        l_min: int | None = None,
        dtype: torch.dtype | None = None,
        precision: str | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if input_domain not in ("time", "freq"):
            raise ValueError("input_domain must be 'time' or 'freq'")
        self._input_domain = input_domain
        self._return_tb_crc_status = return_tb_crc_status
        self._resource_grid = pusch_transmitter.resource_grid

        if dtype is None and precision is None:
            self._rdtype, self._cdtype = pusch_transmitter._rdtype, pusch_transmitter._cdtype
        else:
            self._rdtype, self._cdtype = _resolve_dtypes(dtype, precision)
        if device is None:
            device = pusch_transmitter._device
        self._device = device

        if input_domain == "time":
            if l_min is None:
                raise ValueError("l_min must be provided for input_domain='time'")
            self._l_min: int | None = int(l_min)
            self._ofdm_demodulator: OFDMDemodulator | None = OFDMDemodulator(
                fft_size=pusch_transmitter._num_subcarriers,
                l_min=self._l_min,
                cyclic_prefix_length=pusch_transmitter._cyclic_prefix_length,
            )
        else:
            self._l_min = None
            self._ofdm_demodulator = None

        self._perfect_csi = False
        self.register_buffer("_w", None)
        if channel_estimator is None:
            self._channel_estimator = PUSCHLSChannelEstimator(
                self._resource_grid,
                pusch_transmitter._dmrs_length,
                pusch_transmitter._dmrs_additional_position,
                pusch_transmitter._num_cdm_groups_without_data,
                interpolation_type="lin",
            )
        elif channel_estimator == "perfect":
            self._perfect_csi = True
            self._channel_estimator = None
            if pusch_transmitter._precoding == "codebook":
                assert pusch_transmitter._precoder is not None
                w = pusch_transmitter._precoder._w.to(dtype=self._cdtype, device=device)
                # [num_tx, 1, 1, num_antenna_ports, num_layers]
                self.register_buffer("_w", w.unsqueeze(1).unsqueeze(1))
        else:
            self._channel_estimator = channel_estimator

        if stream_management is None:
            rx_tx_association = np.ones((1, pusch_transmitter._num_tx), dtype=bool)
            self._stream_management = StreamManagement(
                rx_tx_association, pusch_transmitter._num_layers
            )
        else:
            self._stream_management = stream_management

        if mimo_detector is None:
            self._mimo_detector = LinearDetector(
                "lmmse",
                "bit",
                "maxlog",
                pusch_transmitter.resource_grid,
                self._stream_management,
                "qam",
                pusch_transmitter._num_bits_per_symbol,
                dtype=self._cdtype,
                device=device,
            )
        else:
            self._mimo_detector = mimo_detector

        self._layer_demapper = LayerDemapper(
            pusch_transmitter._layer_mapper,
            num_bits_per_symbol=pusch_transmitter._num_bits_per_symbol,
        )
        if tb_decoder is None:
            self._tb_decoder = TBDecoder(pusch_transmitter._tb_encoder, device=device)
        else:
            self._tb_decoder = tb_decoder

    @property
    def resource_grid(self) -> ResourceGrid:
        return self._resource_grid

    def forward(
        self,
        y: Tensor,
        no: Union[float, Tensor],
        h: Tensor | None = None,
    ) -> Union[Tensor, tuple[Tensor, Tensor]]:
        if not isinstance(no, Tensor):
            no = torch.tensor(float(no), dtype=y.real.dtype, device=y.device)

        if self._ofdm_demodulator is not None:
            y = self._ofdm_demodulator(y)

        if self._perfect_csi:
            if h is None:
                raise ValueError("h must be provided for perfect CSI")
            if self._input_domain == "time":
                assert self._l_min is not None
                h = time_to_ofdm_channel(h, self._resource_grid, self._l_min)
            if self._w is not None:
                w = self._w.to(dtype=h.dtype, device=h.device)
                # [B, rx, tx, S, F, rx_ant, tx_ant] @ [tx, 1, 1, tx_ant, layers]
                h = h.permute(0, 1, 3, 5, 6, 2, 4)
                h = torch.matmul(h, w)
                h = h.permute(0, 1, 5, 2, 6, 3, 4)
            h_hat = h
            err_var: Tensor | float = torch.zeros(1, dtype=h_hat.real.dtype, device=h_hat.device)
        else:
            assert self._channel_estimator is not None
            h_hat, err_var = self._channel_estimator(y, no)

        llr = self._mimo_detector(y, h_hat, err_var, no)
        llr = self._layer_demapper(llr)
        b_hat, tb_crc_status = self._tb_decoder(llr)
        if self._return_tb_crc_status:
            return b_hat, tb_crc_status
        return b_hat

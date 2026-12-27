"""Fused end-to-end 5G NR PUSCH link (TX -> OFDMChannel -> RX) with CUDA-graph capture.

Composes `PUSCHTransmitter`, `OFDMChannel` (over CDL, TDL, or any CIR generator),
and `PUSCHReceiver` (with our Rust/CUDA `Demapper`, `LDPC5GDecoder`, and optional
MIMO detectors), and on CUDA optionally captures the entire slot simulation into a
reusable `torch.cuda.CUDAGraph` keyed by `batch_size` (with an in-place `no` buffer
so any `ebno_db` replays the same graph with zero Python/launch overhead).
"""

from typing import Union

import torch
from torch import Tensor, nn

from sionna_rs.links.coded_ofdm import ebno_db_to_no_ofdm
from sionna_rs.phy.channel import OFDMChannel
from sionna_rs.phy.nr import PUSCHConfig, PUSCHReceiver, PUSCHTransmitter

__all__ = ["PUSCHLink"]


class PUSCHLink(nn.Module):
    """End-to-end 5G NR PUSCH link over an OFDM fading channel.

    :param pusch_configs: a `PUSCHConfig` or list of `PUSCHConfig` (one per TX).
    :param channel_model: a CIR generator such as `CDL` or `TDL`.
    :param perfect_csi: if `True`, pass the true OFDM channel to `PUSCHReceiver`;
        otherwise run `PUSCHLSChannelEstimator` (`interpolation_type="lin"`).
    :param normalize_channel: normalize the OFDM channel to unit average energy.
    :param num_bp_iter: number of LDPC belief-propagation iterations.
    :param cn_update: LDPC check-node update rule (`"boxplus-phi"`, `"minsum"`, ...).
    :param use_cuda_graph: on CUDA, capture and replay the full slot graph per
        `batch_size` (eliminates Python and kernel-launch overhead).
    :param device: target device (`"cpu"`, `"cuda"`, ...).
    """

    def __init__(
        self,
        pusch_configs: Union[PUSCHConfig, list[PUSCHConfig]],
        channel_model: nn.Module,
        *,
        perfect_csi: bool = False,
        normalize_channel: bool = True,
        num_bp_iter: int = 20,
        cn_update: str = "boxplus-phi",
        mimo_detector: nn.Module | None = None,
        channel_estimator=None,
        use_cuda_graph: bool = True,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.device = torch.device("cpu" if device is None else device)
        self.perfect_csi = bool(perfect_csi)
        self.use_cuda_graph = bool(use_cuda_graph) and self.device.type == "cuda"

        self.transmitter = PUSCHTransmitter(
            pusch_configs,
            return_bits=True,
            output_domain="freq",
            precision="single",
            device=self.device,
        )
        self.resource_grid = self.transmitter.resource_grid
        self.channel = OFDMChannel(
            channel_model,
            self.resource_grid,
            normalize_channel=normalize_channel,
            return_channel=self.perfect_csi,
        )

        from sionna_rs.phy.nr.tb_decoder import TBDecoder

        tb_decoder = TBDecoder(
            self.transmitter._tb_encoder,
            num_bp_iter=num_bp_iter,
            cn_update=cn_update,
            device=self.device,
        )
        est = "perfect" if self.perfect_csi else channel_estimator
        self.receiver = PUSCHReceiver(
            self.transmitter,
            channel_estimator=est,
            mimo_detector=mimo_detector,
            tb_decoder=tb_decoder,
            return_tb_crc_status=True,
            input_domain="freq",
            precision="single",
            device=self.device,
        )

        pc0 = self.transmitter._pusch_configs[0]
        self._num_bits_per_symbol = int(pc0.tb.num_bits_per_symbol)
        self._target_coderate = float(pc0.tb.target_coderate)
        self._graphs: dict[int, tuple[torch.cuda.CUDAGraph, Tensor, Tensor, Tensor, Tensor]] = {}
        self.to(self.device)

    def _run_eager(self, batch_size: int, no: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x, b = self.transmitter(batch_size)
        if self.perfect_csi:
            y, h = self.channel(x, no)
            b_hat, crc_ok = self.receiver(y, no, h)
        else:
            y = self.channel(x, no)
            b_hat, crc_ok = self.receiver(y, no)
        return b, b_hat, crc_ok

    def _get_or_capture(self, batch_size: int, no_val: float):
        entry = self._graphs.get(batch_size)
        if entry is not None:
            return entry

        no_buf = torch.tensor(no_val, dtype=torch.float32, device=self.device)
        # Warm up on a side stream so all lazy caches (e.g. scrambler seq, CUDA pools)
        # are populated before capture.
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                _ = self._run_eager(batch_size, no_buf)
        torch.cuda.current_stream(device=self.device).wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            b_out, b_hat_out, crc_out = self._run_eager(batch_size, no_buf)

        entry = (graph, no_buf, b_out, b_hat_out, crc_out)
        self._graphs[batch_size] = entry
        return entry

    @torch.no_grad()
    def forward(self, batch_size: int, ebno_db: float) -> tuple[Tensor, Tensor, Tensor]:
        """Simulate `batch_size` 5G NR PUSCH slots at `ebno_db`.

        Returns `(b, b_hat, tb_crc_status)`. Later calls leave these tensors
        unchanged, including when replaying the same CUDA graph.
        """
        no_val = ebno_db_to_no_ofdm(
            float(ebno_db),
            self._num_bits_per_symbol,
            self._target_coderate,
            self.resource_grid,
        )
        if self.use_cuda_graph:
            graph, no_buf, b_out, b_hat_out, crc_out = self._get_or_capture(batch_size, no_val)
            no_buf.fill_(no_val)
            graph.replay()
            # Every replay writes to the same three captured storage buffers.
            return b_out.clone(), b_hat_out.clone(), crc_out.clone()

        no_t = torch.tensor(no_val, dtype=torch.float32, device=self.device)
        return self._run_eager(batch_size, no_t)

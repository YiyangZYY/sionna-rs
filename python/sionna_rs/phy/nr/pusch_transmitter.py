"""5G NR PUSCH transmitter.

Follows `sionna/phy/nr/pusch_transmitter.py` in Sionna 2.2.1 (kind a, plain PyTorch).
"""

from typing import Union

import torch
from torch import Tensor, nn

from sionna_rs.phy.mapping import BinarySource, Mapper
from sionna_rs.phy.nr.config import Config
from sionna_rs.phy.nr.layer_mapping import LayerMapper
from sionna_rs.phy.nr.pusch_config import PUSCHConfig, check_pusch_configs
from sionna_rs.phy.nr.pusch_pilot_pattern import PUSCHPilotPattern
from sionna_rs.phy.nr.pusch_precoder import PUSCHPrecoder
from sionna_rs.phy.nr.tb_encoder import TBEncoder
from sionna_rs.phy.ofdm import OFDMModulator, ResourceGrid, ResourceGridMapper

__all__ = ["PUSCHTransmitter"]


def _resolve_dtypes(dtype: torch.dtype | None, precision: str | None) -> tuple[torch.dtype, torch.dtype]:
    if precision is not None:
        if precision == "single":
            return torch.float32, torch.complex64
        if precision == "double":
            return torch.float64, torch.complex128
        raise ValueError("precision must be 'single' or 'double'")
    if dtype is None or dtype in (torch.float32, torch.complex64):
        return torch.float32, torch.complex64
    if dtype in (torch.float64, torch.complex128):
        return torch.float64, torch.complex128
    raise ValueError(f"Unsupported dtype {dtype}")


class PUSCHTransmitter(nn.Module):
    """Generates batches of 5G NR PUSCH slots in frequency or time domain."""

    def __init__(
        self,
        pusch_configs: Union[PUSCHConfig, list[PUSCHConfig]],
        return_bits: bool = True,
        output_domain: str = "freq",
        verbose: bool = False,
        dtype: torch.dtype | None = None,
        precision: str | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(return_bits, bool):
            raise TypeError("return_bits must be bool")
        if output_domain not in ("time", "freq"):
            raise ValueError("output_domain must be 'time' or 'freq'")
        if not isinstance(verbose, bool):
            raise TypeError("verbose must be bool")

        self._return_bits = return_bits
        self._output_domain = output_domain
        self._verbose = verbose
        self._rdtype, self._cdtype = _resolve_dtypes(dtype, precision)
        self._device = device

        if isinstance(pusch_configs, PUSCHConfig):
            pusch_configs = [pusch_configs]
        params = check_pusch_configs(pusch_configs)
        for key, val in params.items():
            setattr(self, f"_{key}", val)
        self._pusch_configs = pusch_configs

        self._binary_source = BinarySource(dtype=self._rdtype, device=device) if return_bits else None
        self._tb_encoder = TBEncoder(
            target_tb_size=self._tb_size,
            num_coded_bits=self._num_coded_bits,
            target_coderate=self._target_coderate,
            num_bits_per_symbol=self._num_bits_per_symbol,
            num_layers=self._num_layers,
            n_rnti=self._n_rnti,
            n_id=self._n_id,
            channel_type="PUSCH",
            codeword_index=0,
            use_scrambler=True,
            verbose=verbose,
            device=device,
        )
        self._layer_mapper = LayerMapper(num_layers=self._num_layers)
        self._mapper = Mapper(
            "qam",
            self._num_bits_per_symbol,
            dtype=self._cdtype,
            device=device,
        )
        self._pilot_pattern = PUSCHPilotPattern(
            self._pusch_configs, dtype=self._cdtype, device=device
        )
        self._resource_grid = ResourceGrid(
            num_ofdm_symbols=self._num_ofdm_symbols,
            fft_size=self._num_subcarriers,
            subcarrier_spacing=self._subcarrier_spacing,
            num_tx=self._num_tx,
            num_streams_per_tx=self._num_layers,
            cyclic_prefix_length=self._cyclic_prefix_length,
            pilot_pattern=self._pilot_pattern,
            dtype=self._cdtype,
            device=device,
        )
        self._resource_grid_mapper = ResourceGridMapper(self._resource_grid)
        if self._precoding == "codebook":
            self._precoder: PUSCHPrecoder | None = PUSCHPrecoder(
                self._precoding_matrices, dtype=self._cdtype, device=device
            )
        else:
            self._precoder = None
        if output_domain == "time":
            self._ofdm_modulator: OFDMModulator | None = OFDMModulator(self._cyclic_prefix_length)
        else:
            self._ofdm_modulator = None

    @property
    def resource_grid(self) -> ResourceGrid:
        return self._resource_grid

    @property
    def pilot_pattern(self) -> PUSCHPilotPattern:
        return self._pilot_pattern

    def show(self) -> None:
        self._pusch_configs[0].carrier.show()
        Config.show(self._pusch_configs[0])
        for idx, p in enumerate(self._pusch_configs):
            print(f"---- UE {idx} ----")
            p.dmrs.show()
            p.tb.show()

    def forward(self, inputs: Union[int, Tensor]) -> Union[Tensor, tuple[Tensor, Tensor]]:
        if self._return_bits:
            assert self._binary_source is not None
            b = self._binary_source([int(inputs), self._num_tx, self._tb_size])
        else:
            assert isinstance(inputs, Tensor)
            b = inputs

        c = self._tb_encoder(b)
        x_map = self._mapper(c)
        x_layer = self._layer_mapper(x_map)
        x_grid = self._resource_grid_mapper(x_layer)
        x_pre = self._precoder(x_grid) if self._precoder is not None else x_grid
        x = self._ofdm_modulator(x_pre) if self._ofdm_modulator is not None else x_pre

        if self._return_bits:
            return x, b
        return x

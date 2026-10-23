"""OFDM channel detection wrappers: `OFDMDetector`, `OFDMDetectorWithPrior`,
`LinearDetector`, `MaximumLikelihoodDetector`, `MaximumLikelihoodDetectorWithPrior`,
`KBestDetector`, `EPDetector`, and `MMSEPICDetector`.

Follows `sionna/phy/ofdm/detection.py` in Sionna 2.2.1 (kind a, plain PyTorch;
wraps the MIMO detectors in `sionna_rs.phy.mimo`, which run in Rust/CUDA).
"""

from collections.abc import Callable

import torch
from torch import Tensor, nn

from sionna_rs.phy.mapping import Constellation
from sionna_rs.phy.mapping.constellation import check_or_create
from sionna_rs.phy.mimo import (
    EPDetector as EPDetector_,
    KBestDetector as KBestDetector_,
    LinearDetector as LinearDetector_,
    MMSEPICDetector as MMSEPICDetector_,
    MaximumLikelihoodDetector as MaximumLikelihoodDetector_,
    StreamManagement,
)
from sionna_rs.phy.ofdm.resource_grid import RemoveNulledSubcarriers, ResourceGrid

__all__ = [
    "OFDMDetector",
    "OFDMDetectorWithPrior",
    "MaximumLikelihoodDetector",
    "MaximumLikelihoodDetectorWithPrior",
    "LinearDetector",
    "KBestDetector",
    "EPDetector",
    "MMSEPICDetector",
]


class OFDMDetector(nn.Module):
    """Wraps a MIMO detector callable `(y, h, s) -> z` for an OFDM `ResourceGrid`."""

    def __init__(
        self,
        detector: Callable,
        output: str,
        resource_grid: ResourceGrid,
        stream_management: StreamManagement,
    ) -> None:
        super().__init__()
        self._detector = detector
        self._resource_grid = resource_grid
        self._stream_management = stream_management
        self._remove_nulled = RemoveNulledSubcarriers(resource_grid)
        self._output = output

        mask = resource_grid.pilot_pattern.mask
        num_data = resource_grid.pilot_pattern.num_data_symbols
        data_ind = torch.argsort(mask.flatten(-2), dim=-1, descending=False, stable=True)
        self.register_buffer("_data_ind", data_ind[..., :num_data].to(torch.long), persistent=False)
        self.register_buffer(
            "_desired_ind",
            torch.as_tensor(stream_management.detection_desired_ind, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_undesired_ind",
            torch.as_tensor(stream_management.detection_undesired_ind, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_stream_ind",
            torch.as_tensor(stream_management.stream_ind, dtype=torch.long),
            persistent=False,
        )

    def _preprocess_inputs(
        self,
        y: Tensor,
        h_hat: Tensor,
        err_var: Tensor | float,
        no: Tensor | float,
    ) -> tuple[Tensor, Tensor, Tensor]:
        cdtype = y.dtype
        rdtype = y.real.dtype
        device = y.device
        sm = self._stream_management

        y_eff = self._remove_nulled(y)
        y_dt = y_eff.permute(0, 1, 3, 4, 2)  # [B, num_rx, S_ofdm, F_eff, num_rx_ant]

        err_t = torch.as_tensor(err_var, dtype=rdtype, device=device).broadcast_to(h_hat.shape)
        err_dt = err_t.permute(0, 1, 5, 6, 2, 3, 4).flatten(-2).to(cdtype)

        # h_hat: [B, num_rx, num_rx_ant, num_tx, num_streams_per_tx, S_ofdm, F_eff]
        h_flat = h_hat.permute(1, 3, 4, 0, 2, 5, 6).flatten(0, 2)
        h_des = h_flat[self._desired_ind.to(device)]
        h_und = h_flat[self._undesired_ind.to(device)]

        h_des = h_des.reshape(sm.num_rx, sm.num_streams_per_rx, *h_des.shape[1:])
        h_und = h_und.reshape(sm.num_rx, -1, *h_und.shape[1:])

        h_des = h_des.permute(2, 0, 4, 5, 3, 1).to(cdtype)
        h_und = h_und.permute(2, 0, 4, 5, 3, 1).to(cdtype)

        no_t = torch.as_tensor(no, dtype=rdtype, device=device)
        while no_t.ndim < 3:
            no_t = no_t.unsqueeze(-1)
        no_dt = no_t.broadcast_to(y.shape[:3])
        while no_dt.ndim < y.ndim:
            no_dt = no_dt.unsqueeze(-1)
        no_dt = no_dt.permute(0, 1, 3, 4, 2).to(cdtype)

        s_inf = h_und @ h_und.mH
        s_no = torch.diag_embed(no_dt)
        s_csi = torch.diag_embed(err_dt.sum(dim=-1))
        s = (s_inf + s_no + s_csi).to(cdtype)
        return y_dt, h_des, s

    def _extract_datasymbols(self, z: Tensor) -> Tensor:
        sm = self._stream_management
        rank_expanded = z.ndim < 6
        while z.ndim < 6:
            z = z.unsqueeze(-1)

        # [B, num_rx, S_ofdm, F_eff, num_streams_per_rx, K_or_P]
        # -> [num_rx, num_streams_per_rx, S_ofdm, F_eff, K_or_P, B]
        z = z.permute(1, 4, 2, 3, 5, 0).flatten(0, 1)
        z = z[self._stream_ind.to(z.device)]
        z = z.reshape(sm.num_tx, sm.num_streams_per_tx, *z.shape[1:])
        z = z.flatten(2, 3)

        idx = self._data_ind.to(z.device).unsqueeze(-1).unsqueeze(-1).expand(
            -1, -1, -1, z.shape[3], z.shape[4]
        )
        z = torch.gather(z, 2, idx)
        z = z.permute(4, 0, 1, 2, 3)

        if self._output == "bit":
            z = z.flatten(3, 4)
        if rank_expanded:
            z = z.squeeze(-1)
        return z

    def forward(
        self,
        y: Tensor,
        h_hat: Tensor,
        err_var: Tensor | float,
        no: Tensor | float,
    ) -> Tensor:
        y_dt, h_des, s = self._preprocess_inputs(y, h_hat, err_var, no)
        z = self._detector(y_dt, h_des, s)
        return self._extract_datasymbols(z)


class OFDMDetectorWithPrior(OFDMDetector):
    """Wraps a MIMO detector with prior `(y, h, s, prior) -> z` for an OFDM `ResourceGrid`."""

    def __init__(
        self,
        detector: Callable,
        output: str,
        resource_grid: ResourceGrid,
        stream_management: StreamManagement,
        constellation_type: str | None = None,
        num_bits_per_symbol: int | None = None,
        constellation: Constellation | None = None,
        dtype: torch.dtype = torch.complex64,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__(detector, output, resource_grid, stream_management)
        self._constellation = check_or_create(
            constellation_type, num_bits_per_symbol, constellation, dtype, device
        )
        rg_type = resource_grid.build_type_grid()
        data_scatter = torch.nonzero(self._remove_nulled(rg_type) == 0, as_tuple=False)
        self.register_buffer("_data_ind_scatter", data_scatter, persistent=False)
        self._prior_dim = (
            self._constellation.num_bits_per_symbol
            if output == "bit"
            else self._constellation.num_points
        )

    def forward(
        self,
        y: Tensor,
        h_hat: Tensor,
        prior: Tensor,
        err_var: Tensor | float,
        no: Tensor | float,
    ) -> Tensor:
        y_dt, h_des, s = self._preprocess_inputs(y, h_hat, err_var, no)

        if self._output == "bit":
            prior = prior.reshape(
                *prior.shape[:3],
                self._resource_grid.pilot_pattern.num_data_symbols,
                self._constellation.num_bits_per_symbol,
            )
        if prior.is_complex():
            prior = prior.real

        batch_size = prior.shape[0]
        num_rx = y.shape[1]
        rg = self._resource_grid

        prior_flat = prior.permute(1, 2, 3, 4, 0).flatten(0, 2)
        template = torch.zeros(
            (
                rg.num_tx,
                rg.num_streams_per_tx,
                rg.num_ofdm_symbols,
                rg.num_effective_subcarriers,
                self._prior_dim,
                batch_size,
            ),
            dtype=prior.dtype,
            device=prior.device,
        )
        idx = self._data_ind_scatter.to(prior.device)
        template = template.index_put((idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]), prior_flat)

        prior_rg = template.permute(5, 2, 3, 0, 1, 4).flatten(3, 4)
        prior_rg = prior_rg.unsqueeze(1).expand(-1, num_rx, -1, -1, -1, -1)

        z = self._detector(y_dt, h_des, s, prior_rg)
        return self._extract_datasymbols(z)


class LinearDetector(OFDMDetector):
    """Linear detector (`"lmmse"`, `"zf"`, `"mf"`, or custom) for OFDM MIMO."""

    def __init__(
        self,
        equalizer: str | Callable,
        output: str,
        demapping_method: str,
        resource_grid: ResourceGrid,
        stream_management: StreamManagement,
        constellation_type: str | None = None,
        num_bits_per_symbol: int | None = None,
        constellation: Constellation | None = None,
        hard_out: bool = False,
        dtype: torch.dtype = torch.complex64,
        device: torch.device | str | None = None,
    ) -> None:
        detector = LinearDetector_(
            equalizer=equalizer,
            output=output,
            demapping_method=demapping_method,
            constellation_type=constellation_type,
            num_bits_per_symbol=num_bits_per_symbol,
            constellation=constellation,
            hard_out=hard_out,
            dtype=dtype,
            device=device,
        )
        super().__init__(detector, output, resource_grid, stream_management)


class MaximumLikelihoodDetector(OFDMDetector):
    """Maximum-likelihood (ML) detector for OFDM MIMO."""

    def __init__(
        self,
        output: str,
        demapping_method: str,
        resource_grid: ResourceGrid,
        stream_management: StreamManagement,
        constellation_type: str | None = None,
        num_bits_per_symbol: int | None = None,
        constellation: Constellation | None = None,
        hard_out: bool = False,
        dtype: torch.dtype = torch.complex64,
        device: torch.device | str | None = None,
    ) -> None:
        detector = MaximumLikelihoodDetector_(
            output=output,
            demapping_method=demapping_method,
            num_streams=stream_management.num_streams_per_rx,
            constellation_type=constellation_type,
            num_bits_per_symbol=num_bits_per_symbol,
            constellation=constellation,
            hard_out=hard_out,
            dtype=dtype,
            device=device,
        )
        super().__init__(detector, output, resource_grid, stream_management)


class MaximumLikelihoodDetectorWithPrior(OFDMDetectorWithPrior):
    """Maximum-likelihood (ML) detector with prior for OFDM MIMO."""

    def __init__(
        self,
        output: str,
        demapping_method: str,
        resource_grid: ResourceGrid,
        stream_management: StreamManagement,
        constellation_type: str | None = None,
        num_bits_per_symbol: int | None = None,
        constellation: Constellation | None = None,
        hard_out: bool = False,
        dtype: torch.dtype = torch.complex64,
        device: torch.device | str | None = None,
    ) -> None:
        detector = MaximumLikelihoodDetector_(
            output=output,
            demapping_method=demapping_method,
            num_streams=stream_management.num_streams_per_rx,
            constellation_type=constellation_type,
            num_bits_per_symbol=num_bits_per_symbol,
            constellation=constellation,
            hard_out=hard_out,
            dtype=dtype,
            device=device,
        )
        super().__init__(
            detector,
            output,
            resource_grid,
            stream_management,
            constellation_type=constellation_type,
            num_bits_per_symbol=num_bits_per_symbol,
            constellation=constellation,
            dtype=dtype,
            device=device,
        )


class KBestDetector(OFDMDetector):
    """K-Best detector for OFDM MIMO."""

    def __init__(
        self,
        output: str,
        num_streams: int,
        k: int,
        resource_grid: ResourceGrid,
        stream_management: StreamManagement,
        constellation_type: str | None = None,
        num_bits_per_symbol: int | None = None,
        constellation: Constellation | None = None,
        hard_out: bool = False,
        use_real_rep: bool = False,
        list2llr: Callable | None = None,
        dtype: torch.dtype = torch.complex64,
        device: torch.device | str | None = None,
    ) -> None:
        detector = KBestDetector_(
            output=output,
            num_streams=num_streams,
            k=k,
            constellation_type=constellation_type,
            num_bits_per_symbol=num_bits_per_symbol,
            constellation=constellation,
            hard_out=hard_out,
            use_real_rep=use_real_rep,
            list2llr=list2llr,
            dtype=dtype,
            device=device,
        )
        super().__init__(detector, output, resource_grid, stream_management)


class EPDetector(OFDMDetector):
    """Expectation Propagation (EP) detector for OFDM MIMO."""

    def __init__(
        self,
        output: str,
        resource_grid: ResourceGrid,
        stream_management: StreamManagement,
        num_bits_per_symbol: int,
        hard_out: bool = False,
        l: int = 10,
        beta: float = 0.9,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        detector = EPDetector_(
            output=output,
            num_bits_per_symbol=num_bits_per_symbol,
            hard_out=hard_out,
            l=l,
            beta=beta,
            dtype=dtype,
            device=device,
        )
        super().__init__(detector, output, resource_grid, stream_management)


class MMSEPICDetector(OFDMDetectorWithPrior):
    """MMSE-PIC detector for OFDM MIMO."""

    def __init__(
        self,
        output: str,
        demapping_method: str,
        resource_grid: ResourceGrid,
        stream_management: StreamManagement,
        num_iter: int = 1,
        constellation_type: str | None = None,
        num_bits_per_symbol: int | None = None,
        constellation: Constellation | None = None,
        hard_out: bool = False,
        dtype: torch.dtype = torch.complex64,
        device: torch.device | str | None = None,
    ) -> None:
        detector = MMSEPICDetector_(
            output=output,
            demapping_method=demapping_method,
            num_iter=num_iter,
            constellation_type=constellation_type,
            num_bits_per_symbol=num_bits_per_symbol,
            constellation=constellation,
            hard_out=hard_out,
            dtype=dtype,
            device=device,
        )
        super().__init__(
            detector,
            output,
            resource_grid,
            stream_management,
            constellation_type=constellation_type,
            num_bits_per_symbol=num_bits_per_symbol,
            constellation=constellation,
            dtype=dtype,
            device=device,
        )

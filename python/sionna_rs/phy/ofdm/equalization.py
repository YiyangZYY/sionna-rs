"""OFDM MIMO linear equalizers: `OFDMEqualizer`, `LMMSEEqualizer`, `ZFEqualizer`, `MFEqualizer`.

Follows `OFDMEqualizer`, `LMMSEEqualizer`, `ZFEqualizer`, and `MFEqualizer` in
Sionna 2.2.1's `sionna/phy/ofdm/equalization.py` (kind a, plain PyTorch).
"""

from collections.abc import Callable

import torch
from torch import Tensor, nn

from sionna_rs.phy.mimo.equalization import lmmse_equalizer, mf_equalizer, zf_equalizer
from sionna_rs.phy.mimo.stream_management import StreamManagement
from sionna_rs.phy.ofdm.resource_grid import RemoveNulledSubcarriers, ResourceGrid

__all__ = [
    "OFDMEqualizer",
    "LMMSEEqualizer",
    "ZFEqualizer",
    "MFEqualizer",
]


def _expand_trailing(t: Tensor, target_rank: int) -> Tensor:
    diff = target_rank - t.dim()
    return t if diff <= 0 else t.reshape(tuple(t.shape) + (1,) * diff)


class OFDMEqualizer(nn.Module):
    """Wraps a per-RE MIMO equalizer `(y, h, s) -> (x_hat, no_eff)` for an OFDM grid.

    Inputs:
    - `y`: `[batch, num_rx, num_rx_ant, num_ofdm_symbols, fft_size]` complex
    - `h_hat`: `[batch, num_rx, num_rx_ant, num_tx, num_streams_per_tx, num_ofdm_symbols, num_eff_sc]`
    - `err_var`: float or tensor broadcastable to `h_hat.shape`
    - `no`: float or tensor broadcastable to `[batch, num_rx, num_rx_ant]`

    Outputs `(x_hat, no_eff)` of shape `[batch, num_tx, num_streams_per_tx, num_data_symbols]`.
    """

    def __init__(self, equalizer: Callable, resource_grid: ResourceGrid,
                 stream_management: StreamManagement):
        super().__init__()
        if not callable(equalizer):
            raise TypeError("`equalizer` must be callable.")
        self._equalizer = equalizer
        self._resource_grid = resource_grid
        self._stream_management = stream_management
        self._remove_nulled_scs = RemoveNulledSubcarriers(resource_grid)

        mask = resource_grid.pilot_pattern.mask
        dev = mask.device
        num_data = resource_grid.pilot_pattern.num_data_symbols
        flat_mask = mask.reshape(*mask.shape[:-2], -1)
        data_ind = torch.argsort(flat_mask, dim=-1, stable=True)[..., :num_data]
        self.register_buffer("_data_ind", data_ind, persistent=False)
        self.register_buffer("_desired_ind",
                             torch.as_tensor(stream_management.detection_desired_ind,
                                             dtype=torch.int64, device=dev),
                             persistent=False)
        self.register_buffer("_undesired_ind",
                             torch.as_tensor(stream_management.detection_undesired_ind,
                                             dtype=torch.int64, device=dev),
                             persistent=False)
        self.register_buffer("_stream_ind",
                             torch.as_tensor(stream_management.stream_ind,
                                             dtype=torch.int64, device=dev),
                             persistent=False)

    def forward(self, y: Tensor, h_hat: Tensor, err_var: float | Tensor,
                no: float | Tensor) -> tuple[Tensor, Tensor]:
        dev = y.device
        cdtype = y.dtype
        rdtype = y.real.dtype
        b, n_rx, n_rxa = y.shape[0], y.shape[1], y.shape[2]
        n_sym = h_hat.shape[5]
        n_sc = h_hat.shape[6]
        sm = self._stream_management

        y_eff = self._remove_nulled_scs(y)
        y_dt = y_eff.permute(0, 1, 3, 4, 2)  # [B, Rx, S, F, RxA]

        err_t = (err_var.to(device=dev, dtype=rdtype) if isinstance(err_var, Tensor)
                 else torch.tensor(float(err_var), dtype=rdtype, device=dev))
        err_dt = err_t.broadcast_to(h_hat.shape).permute(0, 1, 5, 6, 2, 3, 4)
        err_dt = err_dt.reshape(b, n_rx, n_sym, n_sc, n_rxa, -1).to(cdtype)

        # Split desired and interfering streams.
        # h_dt: [Rx * Tx * Str, B, RxA, S, F]
        h_dt = h_hat.permute(1, 3, 4, 0, 2, 5, 6).reshape(-1, b, n_rxa, n_sym, n_sc)
        h_des = torch.index_select(h_dt, 0, self._desired_ind.to(dev)).reshape(
            sm.num_rx, sm.num_streams_per_rx, b, n_rxa, n_sym, n_sc
        ).permute(2, 0, 4, 5, 3, 1).to(cdtype)
        h_undes = torch.index_select(h_dt, 0, self._undesired_ind.to(dev)).reshape(
            sm.num_rx, -1, b, n_rxa, n_sym, n_sc
        ).permute(2, 0, 4, 5, 3, 1).to(cdtype)

        no_t = (no.to(device=dev, dtype=rdtype) if isinstance(no, Tensor)
                else torch.tensor(float(no), dtype=rdtype, device=dev))
        no_dt = _expand_trailing(no_t, 3).broadcast_to(b, n_rx, n_rxa)
        no_dt = _expand_trailing(no_dt, 5).permute(0, 1, 3, 4, 2).to(cdtype)

        s_inf = h_undes @ h_undes.mH
        s_no = torch.diag_embed(no_dt)
        s_csi = torch.diag_embed(err_dt.sum(dim=-1))
        s = (s_inf + s_no + s_csi).to(cdtype)

        # [B, Rx, S, F, num_streams_per_rx]
        x_hat, no_eff = self._equalizer(y_dt, h_des, s)
        no_eff = no_eff.broadcast_to(x_hat.shape).to(rdtype)

        # Reorder RX streams to [B, Tx, num_streams_per_tx, S * F] and gather data REs.
        def _extract_data(t: Tensor) -> Tensor:
            # [B, Rx * num_streams_per_rx, S * F]
            t = t.permute(0, 1, 4, 2, 3).reshape(b, -1, n_sym * n_sc)
            t = torch.index_select(t, 1, self._stream_ind.to(dev))
            t = t.reshape(b, sm.num_tx, sm.num_streams_per_tx, n_sym * n_sc)
            ind = self._data_ind.to(dev).unsqueeze(0).expand(b, -1, -1, -1)
            return torch.gather(t, 3, ind)

        return _extract_data(x_hat), _extract_data(no_eff)


class LMMSEEqualizer(OFDMEqualizer):
    """LMMSE OFDM MIMO equalizer."""

    def __init__(self, resource_grid: ResourceGrid, stream_management: StreamManagement,
                 whiten_interference: bool = True):
        super().__init__(
            lambda y, h, s: lmmse_equalizer(y, h, s, whiten_interference=whiten_interference),
            resource_grid, stream_management,
        )


class ZFEqualizer(OFDMEqualizer):
    """Zero-forcing OFDM MIMO equalizer."""

    def __init__(self, resource_grid: ResourceGrid, stream_management: StreamManagement):
        super().__init__(zf_equalizer, resource_grid, stream_management)


class MFEqualizer(OFDMEqualizer):
    """Matched-filter OFDM MIMO equalizer."""

    def __init__(self, resource_grid: ResourceGrid, stream_management: StreamManagement):
        super().__init__(mf_equalizer, resource_grid, stream_management)

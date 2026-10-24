"""OFDM MIMO linear equalizers and the SINR after LMMSE equalization.

Follows `OFDMEqualizer`, `LMMSEEqualizer`, `ZFEqualizer`, `MFEqualizer`,
`PostEqualizationSINR` and `LMMSEPostEqualizationSINR` in Sionna 2.2.1's
`sionna/phy/ofdm/equalization.py` (kind a, plain PyTorch).
"""

from collections.abc import Callable

import torch
from torch import Tensor, nn

from sionna_rs.phy.mimo.equalization import (
    lmmse_equalizer,
    lmmse_matrix,
    mf_equalizer,
    zf_equalizer,
)
from sionna_rs.phy.mimo.stream_management import StreamManagement
from sionna_rs.phy.ofdm.resource_grid import RemoveNulledSubcarriers, ResourceGrid

__all__ = [
    "OFDMEqualizer",
    "LMMSEEqualizer",
    "ZFEqualizer",
    "MFEqualizer",
    "PostEqualizationSINR",
    "LMMSEPostEqualizationSINR",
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


class PostEqualizationSINR(nn.Module):
    """Per-stream SINR after a linear receive filter `F` on every resource element.

    For receiver `j` with desired channels `H_d` (one column per stream it
    detects), interfering channels `H_u` and noise variances `no` per antenna,
    stream `m` gets

        SINR_m = |f_m h_m|^2 / (sum_k |f_m h_k|^2 - |f_m h_m|^2 + sum_a |f_ma|^2 no_a)

    where `k` runs over all desired and interfering streams. Subclasses choose `F`.
    """

    def __init__(self, resource_grid: ResourceGrid, stream_management: StreamManagement):
        super().__init__()
        self.resource_grid = resource_grid
        self.stream_management = stream_management

    def get_per_rx_channels(self, h_eff: Tensor) -> tuple[Tensor, Tensor]:
        """Splits `h_eff` into the desired and interfering channels of each receiver.

        :param h_eff: `[batch, num_rx, num_rx_ant, num_tx, num_streams_per_tx, num_ofdm_symbols, num_eff_sc]`.
        :return: `[batch, num_rx, num_ofdm_symbols, num_eff_sc, num_rx_ant, num_streams_per_rx]` and the
            same with `num_interfering_streams_per_rx` columns.
        """
        sm = self.stream_management
        # [num_rx * num_tx * num_streams_per_tx, batch, num_rx_ant, num_ofdm_symbols, num_eff_sc]
        h = h_eff.permute(1, 3, 4, 0, 2, 5, 6).flatten(0, 2)
        desired = torch.as_tensor(sm.detection_desired_ind, device=h.device).long()
        undesired = torch.as_tensor(sm.detection_undesired_ind, device=h.device).long()
        h_d = h[desired].unflatten(0, (sm.num_rx, sm.num_streams_per_rx))
        h_u = h[undesired].unflatten(0, (sm.num_rx, -1))
        return h_d.permute(2, 0, 4, 5, 3, 1), h_u.permute(2, 0, 4, 5, 3, 1)

    def compute_interference_covariance_matrix(self, no: Tensor | None = None,
                                               h_eff_undesired: Tensor | None = None):
        """`diag(no) + H_u H_u^H`, either term optional."""
        s = 0.0
        if no is not None:
            s = torch.diag_embed(no.to(_complex(no.dtype)))
        if h_eff_undesired is not None:
            s = s + h_eff_undesired @ h_eff_undesired.mH
        return s

    def compute_desired_signal_power(self, h_eff_desired: Tensor, f: Tensor) -> Tensor:
        """`|f_m h_m|^2` for each stream `m`."""
        return torch.einsum("...mn,...nm->...m", f, h_eff_desired).abs().square()

    def compute_total_power(self, h_eff_desired: Tensor, h_eff_undesired: Tensor, f: Tensor) -> Tensor:
        """`sum_k |f_m h_k|^2` over all desired and interfering streams `k`."""
        h = torch.cat([h_eff_desired, h_eff_undesired], dim=-1)
        return (f @ h).abs().square().sum(dim=-1)

    def compute_noise_power(self, no: Tensor, f: Tensor) -> Tensor:
        """`sum_a |f_ma|^2 no_a`."""
        return (f.abs().square() * no.real.unsqueeze(-2)).sum(dim=-1)

    def compute_sinr(self, h_eff_desired: Tensor, h_eff_undesired: Tensor, no: Tensor,
                     f: Tensor) -> Tensor:
        """SINR `[batch, num_ofdm_symbols, num_eff_sc, num_rx, num_streams_per_rx]`."""
        signal = self.compute_desired_signal_power(h_eff_desired, f)
        total = self.compute_total_power(h_eff_desired, h_eff_undesired, f)
        interference = torch.clamp(total - signal, min=0.0)  # rounding can make it negative
        noise = self.compute_noise_power(no, f)
        denom = interference + noise
        sinr = torch.where(denom > 0, signal / denom, torch.zeros_like(signal))
        return sinr.permute(0, 2, 3, 1, 4)


class LMMSEPostEqualizationSINR(PostEqualizationSINR):
    """SINR after LMMSE equalization.

    Inputs:
    - `h_eff`: `[batch, num_rx, num_rx_ant, num_tx, num_streams_per_tx, num_ofdm_symbols, num_eff_sc]`
      effective (precoded) channel.
    - `no`: noise variance, `[batch, num_rx, num_rx_ant, num_ofdm_symbols, num_eff_sc]` or its first dims.
    - `h_eff_hat`: the channel the receiver believes in, which designs the filter; `h_eff` if None.
    - `interference_whitening`: whether the filter accounts for the interfering streams.

    Output: `[batch, num_ofdm_symbols, num_eff_sc, num_rx, num_streams_per_rx]` real SINR.
    """

    def forward(self, h_eff: Tensor, no, h_eff_hat: Tensor | None = None,
                interference_whitening: bool = True) -> Tensor:
        if h_eff_hat is None:
            h_eff_hat = h_eff
        b, n_rx, n_ant, _, _, n_sym, n_sc = h_eff.shape
        no = torch.as_tensor(no, dtype=h_eff.real.dtype, device=h_eff.device)
        no = _expand_trailing(no, 5).broadcast_to(b, n_rx, n_ant, n_sym, n_sc)
        no = no.permute(0, 1, 3, 4, 2)  # [batch, num_rx, num_ofdm_symbols, num_eff_sc, num_rx_ant]

        h_d, h_u = self.get_per_rx_channels(h_eff_hat)
        s = self.compute_interference_covariance_matrix(
            no=no, h_eff_undesired=h_u if interference_whitening else None)
        # Whiten with L^{-1}, where S = L L^H, so the noise becomes white with unit power.
        chol, _ = torch.linalg.cholesky_ex(s, check_errors=False)
        eye = torch.eye(chol.shape[-1], dtype=chol.dtype, device=chol.device)
        l_inv = torch.linalg.solve_triangular(chol, eye.expand_as(chol), upper=False)
        h_d, h_u = l_inv @ h_d, l_inv @ h_u

        f = lmmse_matrix(h_d)
        return self.compute_sinr(h_d, h_u, torch.ones_like(no), f)


def _complex(dtype: torch.dtype) -> torch.dtype:
    return dtype if dtype.is_complex else dtype.to_complex()

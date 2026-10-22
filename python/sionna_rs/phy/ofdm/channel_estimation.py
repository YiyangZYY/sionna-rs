"""OFDM channel estimation: LS estimator with nearest-neighbor and linear interpolation.

Follows `BaseChannelEstimator`, `BasePilotChannelEstimator`, `LSChannelEstimator`,
`BaseChannelInterpolator`, `NearestNeighborInterpolator`, and `LinearInterpolator`
in Sionna 2.2.1's `sionna/phy/ofdm/channel_estimation.py` (kind a, plain PyTorch).
"""

from abc import ABC, abstractmethod

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sionna_rs.phy.ofdm.pilot_pattern import PilotPattern
from sionna_rs.phy.ofdm.resource_grid import RemoveNulledSubcarriers, ResourceGrid

__all__ = [
    "BaseChannelEstimator",
    "BasePilotChannelEstimator",
    "LSChannelEstimator",
    "BaseChannelInterpolator",
    "NearestNeighborInterpolator",
    "LinearInterpolator",
]


def _expand_to_rank(t: Tensor, target_rank: int, axis: int = -1) -> Tensor:
    diff = target_rank - t.dim()
    if diff <= 0:
        return t
    if axis == 0:
        return t.reshape((1,) * diff + tuple(t.shape))
    return t.reshape(tuple(t.shape) + (1,) * diff)


def _pilot_ind_from_pattern(pilot_pattern: PilotPattern) -> Tensor:
    mask = pilot_pattern.mask
    flat = mask.reshape(*mask.shape[:-2], -1)
    ind = torch.argsort(flat.float(), dim=-1, descending=True, stable=True)
    return ind[..., :pilot_pattern.num_pilot_symbols]


def _estimate_ls_at_pilot_locations(
    y_pilots: Tensor,
    no: float | Tensor,
    pilots: Tensor,
) -> tuple[Tensor, Tensor]:
    pilots = pilots.to(device=y_pilots.device, dtype=y_pilots.dtype)
    pilot_mask = pilots.abs() > 0
    safe_pilots = torch.where(pilot_mask, pilots, torch.ones_like(pilots))
    h_ls = torch.where(pilot_mask, y_pilots / safe_pilots, torch.zeros_like(y_pilots))

    real_dtype = y_pilots.real.dtype
    no_t = (no.to(device=y_pilots.device, dtype=real_dtype) if isinstance(no, Tensor)
            else torch.tensor(float(no), dtype=real_dtype, device=y_pilots.device))
    no_exp = _expand_to_rank(no_t, h_ls.dim(), axis=-1)
    mask_exp = _expand_to_rank(pilot_mask, h_ls.dim(), axis=0)
    safe_exp = _expand_to_rank(safe_pilots, h_ls.dim(), axis=0)
    err_var = torch.where(mask_exp, no_exp / safe_exp.abs().square(), torch.zeros_like(no_exp))
    return h_ls, err_var.expand(h_ls.shape).clone()


class BaseChannelInterpolator(nn.Module, ABC):
    """Abstract base class for OFDM channel estimate interpolators."""

    def __init__(self, time_avg: bool = False):
        super().__init__()
        self._time_avg = bool(time_avg)

    @abstractmethod
    def forward(self, h_hat: Tensor, err_var: Tensor) -> tuple[Tensor, Tensor]:
        raise NotImplementedError


class NearestNeighborInterpolator(BaseChannelInterpolator):
    """Nearest-neighbor (Manhattan distance) interpolation of pilot channel estimates."""

    def __init__(self, pilot_pattern: PilotPattern, time_avg: bool = False):
        super().__init__(time_avg=time_avg)
        if pilot_pattern.num_pilot_symbols <= 0:
            raise ValueError("The pilot pattern cannot be empty")
        dev = pilot_pattern.mask.device
        mask_np = pilot_pattern.mask.cpu().numpy()
        mask_shape = mask_np.shape
        mask = mask_np.reshape(-1, mask_shape[-2], mask_shape[-1])
        pilots = pilot_pattern.pilots.cpu().numpy().reshape(-1, pilot_pattern.num_pilot_symbols)
        if np.max(np.sum(np.abs(pilots) == 0, axis=-1)) >= pilots.shape[-1]:
            raise ValueError("Each pilot sequence must have at least one nonzero entry")

        gather_ind = np.zeros_like(mask, dtype=np.int64)
        freq_gather_ind = np.zeros_like(mask, dtype=np.int64)
        pilot_sym_mask = np.zeros((*mask.shape[:-1], 1), dtype=np.bool_)

        n_sym, n_sc = mask_shape[-2], mask_shape[-1]
        max_dist = n_sym + n_sc
        sc_grid = np.arange(n_sc)[:, None]
        for a in range(mask.shape[0]):
            i_p, j_p = np.where(mask[a])
            zero_p = np.abs(pilots[a]) == 0
            for i in range(n_sym):
                for j in range(n_sc):
                    d = np.abs(i - i_p) + np.abs(j - j_p)
                    d[zero_p] = max_dist
                    gather_ind[a, i, j] = np.argmin(d)

            active = np.flatnonzero(~zero_p)
            for s in range(n_sym):
                sym_pilots = active[i_p[active] == s]
                if sym_pilots.size == 0:
                    continue
                pilot_sym_mask[a, s, 0] = True
                dists = np.abs(sc_grid - j_p[sym_pilots][None, :])
                freq_gather_ind[a, s] = sym_pilots[np.argmin(dists, axis=-1)]

        self.register_buffer("_gather_ind",
                             torch.tensor(gather_ind.reshape(mask_shape), dtype=torch.int64, device=dev),
                             persistent=False)
        self.register_buffer("_frequency_gather_ind",
                             torch.tensor(freq_gather_ind.reshape(mask_shape), dtype=torch.int64, device=dev),
                             persistent=False)
        self.register_buffer("_pilot_symbol_mask",
                             torch.tensor(pilot_sym_mask.reshape(*mask_shape[:-1], 1),
                                          dtype=torch.bool, device=dev),
                             persistent=False)

    def _interpolate(self, inputs: Tensor) -> Tensor:
        # inputs: [B, num_rx, num_rx_ant, num_tx, num_streams, num_pilots]
        dev = inputs.device
        b, n_rx, n_rxa, n_tx, n_str, _ = inputs.shape
        g_ind = (self._frequency_gather_ind if self._time_avg else self._gather_ind).to(dev)
        n_sym, n_sc = g_ind.shape[-2], g_ind.shape[-1]
        flat_ind = g_ind.reshape(1, 1, 1, n_tx, n_str, n_sym * n_sc).expand(b, n_rx, n_rxa, -1, -1, -1)
        out = torch.gather(inputs, -1, flat_ind).reshape(b, n_rx, n_rxa, n_tx, n_str, n_sym, n_sc)

        if self._time_avg:
            pmask = self._pilot_symbol_mask.to(dev)[None, None, None, ...]
            out = out * pmask
            denom = pmask.sum(dim=-2, keepdim=True).to(out.dtype)
            out = (out.sum(dim=-2, keepdim=True) / denom).expand(*out.shape[:-2], n_sym, n_sc)
        return out

    def forward(self, h_hat: Tensor, err_var: Tensor) -> tuple[Tensor, Tensor]:
        return self._interpolate(h_hat), torch.clamp_min(self._interpolate(err_var), 0.0)


class LinearInterpolator(BaseChannelInterpolator):
    """2D linear interpolation (frequency first, then time) of pilot channel estimates."""

    def __init__(self, pilot_pattern: PilotPattern, time_avg: bool = False):
        super().__init__(time_avg=time_avg)
        if pilot_pattern.num_pilot_symbols <= 0:
            raise ValueError("The pilot pattern cannot be empty")
        dev = pilot_pattern.mask.device
        mask_np = pilot_pattern.mask.cpu().numpy()
        mask_shape = mask_np.shape
        mask = mask_np.reshape(-1, mask_shape[-2], mask_shape[-1])
        pilots = pilot_pattern.pilots.cpu().numpy().reshape(-1, pilot_pattern.num_pilot_symbols)
        if np.max(np.sum(np.abs(pilots) == 0, axis=-1)) >= pilots.shape[-1]:
            raise ValueError("Each pilot sequence must have at least one nonzero entry")

        z = np.zeros_like(mask, dtype=pilots.dtype)
        for a in range(z.shape[0]):
            z[a][np.where(mask[a])] = pilots[a]

        n_sym, n_sc = mask_shape[-2], mask_shape[-1]
        x0_f = np.zeros_like(mask, dtype=np.int64)
        x1_f = np.zeros_like(mask, dtype=np.int64)
        no_pilot = np.sum(np.abs(z), axis=-1) == 0
        x0_f[no_pilot] = -1
        x1_f[no_pilot] = -1
        y0_f_ind = x0_f.copy()
        y1_f_ind = x1_f.copy()

        for a in range(z.shape[0]):
            pilot_count = 0
            p_ind = np.where(np.abs(pilots[a]))[0]
            for i in range(n_sym):
                p_ofdm = np.where(np.abs(z[a, i]))[0]
                if len(p_ofdm) == 1:
                    x0_f[a, i] = p_ofdm[0]
                    x1_f[a, i] = p_ofdm[0]
                    y0_f_ind[a, i] = p_ind[pilot_count]
                    y1_f_ind[a, i] = p_ind[pilot_count]
                elif len(p_ofdm) >= 2:
                    x0, x1 = 0, 1
                    for j in range(n_sc):
                        x0_f[a, i, j] = p_ofdm[x0]
                        x1_f[a, i, j] = p_ofdm[x1]
                        y0_f_ind[a, i, j] = p_ind[pilot_count + x0]
                        y1_f_ind[a, i, j] = p_ind[pilot_count + x1]
                        if j == p_ofdm[x1] and x1 < len(p_ofdm) - 1:
                            x0 = x1
                            x1 += 1
                pilot_count += len(p_ofdm)

        y0_t_ind = np.zeros(z.shape[:2], dtype=np.int64)
        y1_t_ind = np.zeros(z.shape[:2], dtype=np.int64)
        for a in range(z.shape[0]):
            ofdm_ind = np.where(np.sum(np.abs(z[a]), axis=-1))[0]
            if len(ofdm_ind) == 1:
                y0_t_ind[a] = ofdm_ind[0]
                y1_t_ind[a] = ofdm_ind[0]
            elif len(ofdm_ind) >= 2:
                x0, x1 = 0, 1
                for i in range(n_sym):
                    y0_t_ind[a, i] = ofdm_ind[x0]
                    y1_t_ind[a, i] = ofdm_ind[x1]
                    if i == ofdm_ind[x1] and x1 < len(ofdm_ind) - 1:
                        x0 = x1
                        x1 += 1

        n_pilot_syms = np.sum(np.sum(np.abs(z.reshape(mask_shape)), axis=-1, keepdims=True) > 0,
                              axis=-2, keepdims=True)

        self.register_buffer("_x_freq", torch.arange(n_sc, dtype=torch.float64, device=dev), persistent=False)
        self.register_buffer("_x_0_freq", torch.tensor(x0_f.reshape(mask_shape), dtype=torch.float64, device=dev),
                             persistent=False)
        self.register_buffer("_x_1_freq", torch.tensor(x1_f.reshape(mask_shape), dtype=torch.float64, device=dev),
                             persistent=False)
        self.register_buffer("_y_0_freq_ind",
                             torch.tensor(y0_f_ind.reshape(mask_shape) + 1, dtype=torch.int64, device=dev),
                             persistent=False)
        self.register_buffer("_y_1_freq_ind",
                             torch.tensor(y1_f_ind.reshape(mask_shape) + 1, dtype=torch.int64, device=dev),
                             persistent=False)
        self.register_buffer("_x_time", torch.arange(n_sym, dtype=torch.float64, device=dev).unsqueeze(-1),
                             persistent=False)
        self.register_buffer("_y_0_time_ind",
                             torch.tensor(y0_t_ind.reshape(mask_shape[:-1]), dtype=torch.int64, device=dev),
                             persistent=False)
        self.register_buffer("_y_1_time_ind",
                             torch.tensor(y1_t_ind.reshape(mask_shape[:-1]), dtype=torch.int64, device=dev),
                             persistent=False)
        self.register_buffer("_num_pilot_ofdm_symbols",
                             torch.tensor(n_pilot_syms, dtype=torch.float64, device=dev),
                             persistent=False)

    def _interpolate(self, inputs: Tensor) -> Tensor:
        dev = inputs.device
        rdtype = inputs.real.dtype if inputs.is_complex() else inputs.dtype
        b, n_rx, n_rxa, n_tx, n_str, _ = inputs.shape
        n_sym, n_sc = self._y_0_freq_ind.shape[-2], self._y_0_freq_ind.shape[-1]

        # Pad leading zero for dummy index 0 (= -1 + 1).
        padded = F.pad(inputs, (1, 0))
        i0 = self._y_0_freq_ind.to(dev).reshape(1, 1, 1, n_tx, n_str, n_sym * n_sc).expand(b, n_rx, n_rxa, -1, -1, -1)
        i1 = self._y_1_freq_ind.to(dev).reshape(1, 1, 1, n_tx, n_str, n_sym * n_sc).expand(b, n_rx, n_rxa, -1, -1, -1)
        y0 = torch.gather(padded, -1, i0).reshape(b, n_rx, n_rxa, n_tx, n_str, n_sym, n_sc)
        y1 = torch.gather(padded, -1, i1).reshape(b, n_rx, n_rxa, n_tx, n_str, n_sym, n_sc)

        xf = self._x_freq.to(dev, dtype=rdtype)
        x0f = self._x_0_freq.to(dev, dtype=rdtype)
        x1f = self._x_1_freq.to(dev, dtype=rdtype)
        dx = x1f - x0f
        slope_f = torch.where(dx != 0, (y1 - y0) / torch.where(dx != 0, dx, torch.ones_like(dx)),
                              torch.zeros_like(y0))
        h_freq = (xf - x0f) * slope_f + y0

        if self._time_avg:
            n_p = self._num_pilot_ofdm_symbols.to(dev, dtype=rdtype)
            h_freq = (h_freq.sum(dim=-2, keepdim=True) / n_p).expand(b, n_rx, n_rxa, n_tx, n_str, n_sym, n_sc)

        t0_ind = self._y_0_time_ind.to(dev).reshape(1, 1, 1, n_tx, n_str, n_sym, 1).expand(b, n_rx, n_rxa, -1, -1, -1, n_sc)
        t1_ind = self._y_1_time_ind.to(dev).reshape(1, 1, 1, n_tx, n_str, n_sym, 1).expand(b, n_rx, n_rxa, -1, -1, -1, n_sc)
        yt0 = torch.gather(h_freq, -2, t0_ind)
        yt1 = torch.gather(h_freq, -2, t1_ind)

        xt = self._x_time.to(dev, dtype=rdtype)
        x0t = self._y_0_time_ind.to(dev, dtype=rdtype).unsqueeze(-1)
        x1t = self._y_1_time_ind.to(dev, dtype=rdtype).unsqueeze(-1)
        dt = x1t - x0t
        slope_t = torch.where(dt != 0, (yt1 - yt0) / torch.where(dt != 0, dt, torch.ones_like(dt)),
                              torch.zeros_like(yt0))
        return (xt - x0t) * slope_t + yt0

    def forward(self, h_hat: Tensor, err_var: Tensor) -> tuple[Tensor, Tensor]:
        return self._interpolate(h_hat), torch.clamp_min(self._interpolate(err_var), 0.0)


class BaseChannelEstimator(nn.Module, ABC):
    """Abstract base class for OFDM channel estimators."""

    def __init__(self, resource_grid: ResourceGrid):
        super().__init__()
        if not isinstance(resource_grid, ResourceGrid):
            raise TypeError("You must provide a valid instance of ResourceGrid.")
        self._pilot_pattern = resource_grid.pilot_pattern
        self._remove_nulled_scs = RemoveNulledSubcarriers(resource_grid)
        self.register_buffer("_pilot_ind", _pilot_ind_from_pattern(self._pilot_pattern),
                             persistent=False)

    def _extract_pilots(self, y: Tensor) -> Tensor:
        y_eff = self._remove_nulled_scs(y)
        y_flat = y_eff.reshape(*y_eff.shape[:-2], -1)
        p_ind = self._pilot_ind.to(y.device).reshape(1, 1, 1, *self._pilot_ind.shape)
        p_ind = p_ind.expand(y_flat.shape[0], y_flat.shape[1], y_flat.shape[2], -1, -1, -1)
        y_exp = y_flat.unsqueeze(3).unsqueeze(4).expand(-1, -1, -1, p_ind.shape[3], p_ind.shape[4], -1)
        return torch.gather(y_exp, -1, p_ind)

    @abstractmethod
    def forward(self, y: Tensor, no: float | Tensor) -> tuple[Tensor, Tensor]:
        raise NotImplementedError


class BasePilotChannelEstimator(BaseChannelEstimator):
    """Estimates the channel at pilot locations and interpolates over the grid."""

    def __init__(self, resource_grid: ResourceGrid, interpolation_type: str = "nn",
                 interpolator: BaseChannelInterpolator | None = None):
        super().__init__(resource_grid)
        if interpolator is not None:
            if not isinstance(interpolator, BaseChannelInterpolator):
                raise TypeError("`interpolator` must inherit from BaseChannelInterpolator")
            self._interpol = interpolator
        elif interpolation_type == "nn":
            self._interpol = NearestNeighborInterpolator(self._pilot_pattern)
        elif interpolation_type == "lin":
            self._interpol = LinearInterpolator(self._pilot_pattern)
        elif interpolation_type == "lin_time_avg":
            self._interpol = LinearInterpolator(self._pilot_pattern, time_avg=True)
        else:
            raise ValueError("interpolation_type must be one of 'nn', 'lin', 'lin_time_avg'")

    @abstractmethod
    def estimate_at_pilot_locations(self, y_pilots: Tensor, no: float | Tensor) -> tuple[Tensor, Tensor]:
        raise NotImplementedError

    def forward(self, y: Tensor, no: float | Tensor) -> tuple[Tensor, Tensor]:
        y_pilots = self._extract_pilots(y)
        h_hat, err_var = self.estimate_at_pilot_locations(y_pilots, no)
        return self._interpol(h_hat, err_var)


class LSChannelEstimator(BasePilotChannelEstimator):
    """Least-squares OFDM channel estimator with nearest-neighbor or linear interpolation."""

    def estimate_at_pilot_locations(self, y_pilots: Tensor, no: float | Tensor) -> tuple[Tensor, Tensor]:
        return _estimate_ls_at_pilot_locations(y_pilots, no, self._pilot_pattern.pilots)

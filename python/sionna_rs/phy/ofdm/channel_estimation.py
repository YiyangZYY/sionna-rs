"""OFDM channel estimation: LS and LMMSE estimators with nearest-neighbor,
linear, and separable 1D LMMSE interpolation, plus TDL covariance helpers.

Follows `sionna/phy/ofdm/channel_estimation.py` in Sionna 2.2.1 (kind a, plain PyTorch).
"""

from abc import ABC, abstractmethod
import itertools
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sionna_rs.phy.channel.tr38901.tdl import SPEED_OF_LIGHT, _load_tdl_json
from sionna_rs.phy.ofdm.pilot_pattern import PilotPattern
from sionna_rs.phy.ofdm.resource_grid import RemoveNulledSubcarriers, ResourceGrid

__all__ = [
    "BaseChannelEstimator",
    "BasePilotChannelEstimator",
    "LSChannelEstimator",
    "LMMSEChannelEstimator",
    "BaseChannelInterpolator",
    "NearestNeighborInterpolator",
    "LinearInterpolator",
    "tdl_freq_cov_mat",
    "tdl_time_cov_mat",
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


class _LMMSEEstimator1D(nn.Module):
    """Separable 1D LMMSE channel interpolation across the last dimension (`M`),
    used internally by `LMMSEChannelEstimator`."""

    def __init__(
        self,
        pilot_mask: np.ndarray,
        cov_mat: Tensor,
        last_step: bool,
    ) -> None:
        super().__init__()
        if not cov_mat.is_complex():
            raise ValueError("`cov_mat` must be complex")

        cdtype = cov_mat.dtype
        dev = cov_mat.device
        num_tx, num_streams, outer_dim, inner_dim = pilot_mask.shape
        self._inner_dim_size = inner_dim
        self._outer_dim_size = outer_dim
        self._last_step = last_step

        self.register_buffer("_cov_mat", cov_mat.clone(), persistent=False)

        pilot_indices: list[list[list[list[int]]]] = []
        max_num_pil = 0
        vp_tx, vp_st, vp_oi, vp_ii, vp_pil = [], [], [], [], []
        for tx in range(num_tx):
            pilot_indices.append([])
            for st in range(num_streams):
                pilot_indices[-1].append([])
                for oi in range(outer_dim):
                    pilot_indices[-1][-1].append([])
                    num_pil = 0
                    for ii in range(inner_dim):
                        if pilot_mask[tx, st, oi, ii] == 1:
                            pilot_indices[tx][st][oi].append(ii)
                            vp_tx.append(tx)
                            vp_st.append(st)
                            vp_oi.append(oi)
                            vp_ii.append(ii)
                            vp_pil.append(num_pil)
                            num_pil += 1
                    max_num_pil = max(max_num_pil, num_pil)

        for name, vals in [
            ("_vp_tx", vp_tx),
            ("_vp_st", vp_st),
            ("_vp_oi", vp_oi),
            ("_vp_ii", vp_ii),
            ("_vp_pil", vp_pil),
        ]:
            self.register_buffer(name, torch.tensor(vals, dtype=torch.int64, device=dev), persistent=False)

        cov_np = cov_mat.detach().cpu().numpy()
        pil_cov = np.zeros((num_tx, num_streams, outer_dim, max_num_pil, max_num_pil), dtype=np.complex128)
        b_mat = np.zeros((num_tx, num_streams, outer_dim, max_num_pil, inner_dim), dtype=np.complex128)
        pil_loc_row = np.full((num_tx, num_streams, outer_dim, inner_dim, max_num_pil), inner_dim, dtype=np.int64)
        pil_loc_col = np.full((num_tx, num_streams, outer_dim, inner_dim, max_num_pil), inner_dim, dtype=np.int64)
        err_var_mat = np.zeros((num_tx, num_streams, outer_dim, inner_dim, inner_dim), dtype=np.complex128)

        for tx, st, oi in itertools.product(range(num_tx), range(num_streams), range(outer_dim)):
            pil_ind = pilot_indices[tx][st][oi]
            n_pil = len(pil_ind)
            if n_pil > 0:
                sub = np.take(cov_np, pil_ind, axis=0)
                pil_cov[tx, st, oi, :n_pil, :n_pil] = np.take(sub, pil_ind, axis=1)
                b_mat[tx, st, oi, :n_pil, :] = sub
                for p_i, col_i in enumerate(pil_ind):
                    pil_loc_row[tx, st, oi, :, p_i] = np.arange(inner_dim)
                    pil_loc_col[tx, st, oi, :, p_i] = col_i
                m_vec = np.zeros((inner_dim, 1), dtype=np.complex128)
                m_vec[pil_ind, 0] = 1.0
                err_var_mat[tx, st, oi] = cov_np * m_vec

        self.register_buffer("_pil_cov_mat", torch.tensor(pil_cov, dtype=cdtype, device=dev), persistent=False)
        self.register_buffer("_b_mat", torch.tensor(b_mat, dtype=cdtype, device=dev), persistent=False)
        self.register_buffer("_pil_loc_row", torch.tensor(pil_loc_row, dtype=torch.int64, device=dev), persistent=False)
        self.register_buffer("_pil_loc_col", torch.tensor(pil_loc_col, dtype=torch.int64, device=dev), persistent=False)
        self.register_buffer("_err_var_mat", torch.tensor(err_var_mat, dtype=cdtype, device=dev), persistent=False)

    def forward(self, h_hat: Tensor, err_var: Tensor) -> tuple[Tensor, Tensor]:
        batch_size, num_rx, num_rx_ant, num_tx, num_tx_stream = h_hat.shape[:5]
        outer_dim = self._outer_dim_size
        inner_dim = self._inner_dim_size
        cdtype = h_hat.dtype
        rdtype = h_hat.real.dtype
        dev = h_hat.device

        pil_cov = _expand_to_rank(self._pil_cov_mat.to(dtype=cdtype, device=dev), 8, 0).expand(
            batch_size, num_rx, num_rx_ant, -1, -1, -1, -1, -1
        )
        pil_cov_t = pil_cov.permute(3, 4, 5, 6, 7, 0, 1, 2).clone()
        err_var_t = err_var.to(cdtype).permute(3, 4, 5, 6, 0, 1, 2)
        if self._vp_tx.numel() > 0:
            pil_cov_t[self._vp_tx, self._vp_st, self._vp_oi, self._vp_pil, self._vp_pil] += err_var_t[
                self._vp_tx, self._vp_st, self._vp_oi, self._vp_ii
            ]
        a_mat = pil_cov_t.permute(5, 6, 7, 0, 1, 2, 3, 4)

        b_mat = _expand_to_rank(self._b_mat.to(dtype=cdtype, device=dev), 8, 0).expand(
            batch_size, num_rx, num_rx_ant, -1, -1, -1, -1, -1
        )

        # Precision-dependent Tikhonov regularization for high-SNR stability
        eps = torch.finfo(rdtype).eps
        rcond = eps * a_mat.shape[-1]
        diag_mean = a_mat.diagonal(dim1=-2, dim2=-1).abs().mean(dim=-1, keepdim=True).unsqueeze(-1)
        eye = torch.eye(a_mat.shape[-1], dtype=cdtype, device=dev)
        a_mat_reg = a_mat + rcond * diag_mean * eye

        chol, _ = torch.linalg.cholesky_ex(a_mat_reg, check_errors=False)
        y_sol = torch.linalg.solve_triangular(chol, b_mat, upper=False)
        ext_mat = torch.linalg.solve_triangular(chol.mH, y_sol, upper=True).mH

        # Scatter from [..., inner_dim, max_num_pil] to [..., inner_dim, inner_dim]
        ext_mat_t = ext_mat.permute(3, 4, 5, 6, 7, 0, 1, 2)
        ext_full = torch.zeros(
            num_tx, num_tx_stream, outer_dim, inner_dim + 1, inner_dim + 1,
            batch_size, num_rx, num_rx_ant, dtype=cdtype, device=dev,
        )
        tx_i = torch.arange(num_tx, device=dev)[:, None, None, None, None]
        st_i = torch.arange(num_tx_stream, device=dev)[None, :, None, None, None]
        oi_i = torch.arange(outer_dim, device=dev)[None, None, :, None, None]
        ext_full[tx_i, st_i, oi_i, self._pil_loc_row, self._pil_loc_col] = ext_mat_t
        ext_mat = ext_full[:, :, :, :inner_dim, :inner_dim, :, :, :].permute(5, 6, 7, 0, 1, 2, 3, 4)

        h_hat_out = (ext_mat @ h_hat.unsqueeze(-1)).squeeze(-1)

        cov_mat = _expand_to_rank(self._cov_mat.to(dtype=cdtype, device=dev), 8, 0)
        err_var_mat_t = _expand_to_rank(
            self._err_var_mat.to(dtype=cdtype, device=dev), 8, 0
        ).transpose(-1, -2)
        h_var = cov_mat.diagonal(dim1=-2, dim2=-1)
        err_var_out = (h_var - (ext_mat * err_var_mat_t).sum(dim=-1)).real.clamp(min=0.0)

        if not self._last_step:
            ext_mat_h = ext_mat.mH
            h_hat_var_1 = (ext_mat * (cov_mat @ ext_mat_h).transpose(-1, -2)).sum(dim=-1)
            h_hat_var_2 = (
                ext_mat * (err_var.to(cdtype).unsqueeze(-1) * ext_mat_h).transpose(-1, -2)
            ).sum(dim=-1)
            h_hat_var = h_hat_var_1 + h_hat_var_2

            err_var_c = err_var_out.to(cdtype)
            denom = h_hat_var + h_var - err_var_c
            s = torch.where(denom.abs() > 1e-12, 2.0 * h_var / denom, torch.zeros_like(denom))
            h_hat_out = s * h_hat_out
            err_var_out = (
                s * (s - 1.0) * h_hat_var + (1.0 - s) * h_var + s * err_var_c
            ).real.clamp(min=0.0)

        return h_hat_out, err_var_out


class _SpatialLMMSEEstimator1D(nn.Module):
    """Spatial LMMSE smoothing across receive antennas (no interpolation)."""

    def __init__(self, cov_mat: Tensor, last_step: bool) -> None:
        super().__init__()
        if not cov_mat.is_complex():
            raise ValueError("`cov_mat` must be complex")
        self.register_buffer("_cov_mat", cov_mat.clone(), persistent=False)
        self._last_step = last_step

    def forward(self, h_hat: Tensor, err_var: Tensor) -> tuple[Tensor, Tensor]:
        cdtype = h_hat.dtype
        rdtype = h_hat.real.dtype
        dev = h_hat.device
        cov_mat = self._cov_mat.to(dtype=cdtype, device=dev)
        cov_exp = _expand_to_rank(cov_mat, h_hat.dim() + 1, 0)

        lmmse_mat = cov_exp + torch.diag_embed(err_var.to(cdtype))
        eps = torch.finfo(rdtype).eps
        rcond = eps * lmmse_mat.shape[-1]
        diag_mean = lmmse_mat.diagonal(dim1=-2, dim2=-1).abs().mean(dim=-1, keepdim=True).unsqueeze(-1)
        lmmse_mat = lmmse_mat + rcond * diag_mean * torch.eye(lmmse_mat.shape[-1], dtype=cdtype, device=dev)

        chol, _ = torch.linalg.cholesky_ex(lmmse_mat, check_errors=False)
        y_sol = torch.linalg.solve_triangular(chol, cov_exp, upper=False)
        lmmse_mat = torch.linalg.solve_triangular(chol.mH, y_sol, upper=True).mH

        h_hat_out = (lmmse_mat @ h_hat.unsqueeze(-1)).squeeze(-1)

        cov_t_exp = _expand_to_rank(cov_mat.T, lmmse_mat.dim(), 0)
        h_var = cov_exp.diagonal(dim1=-2, dim2=-1)
        err_var_out = (h_var - (cov_t_exp * lmmse_mat).sum(dim=-1)).real.clamp(min=0.0)

        if not self._last_step:
            lmmse_h = lmmse_mat.mH
            h_hat_var_1 = (lmmse_mat * (cov_exp @ lmmse_h).transpose(-1, -2)).sum(dim=-1)
            h_hat_var_2 = (
                lmmse_mat * (err_var.to(cdtype).unsqueeze(-1) * lmmse_h).transpose(-1, -2)
            ).sum(dim=-1)
            h_hat_var = h_hat_var_1 + h_hat_var_2

            err_var_c = err_var_out.to(cdtype)
            denom = h_hat_var + h_var - err_var_c
            s = torch.where(denom.abs() > 1e-12, 2.0 * h_var / denom, torch.zeros_like(denom))
            h_hat_out = s * h_hat_out
            err_var_out = (
                s * (s - 1.0) * h_hat_var + (1.0 - s) * h_var + s * err_var_c
            ).real.clamp(min=0.0)

        return h_hat_out, err_var_out


class LMMSEChannelEstimator(BaseChannelEstimator):
    """Separable LMMSE OFDM channel estimator across time, frequency, and
    (optionally) space, controlled by `order` (e.g. `"t-f"`, `"f-t"`, `"t-f-s"`)."""

    def __init__(
        self,
        resource_grid: ResourceGrid,
        cov_mat_time: Tensor,
        cov_mat_freq: Tensor,
        cov_mat_space: Tensor | None = None,
        order: str = "t-f",
    ) -> None:
        super().__init__(resource_grid)
        order_list = order.split("-")
        if not 2 <= len(order_list) <= 3:
            raise ValueError("Invalid order for filtering.")
        seen: set[str] = set()
        for o in order_list:
            if o not in ("s", "f", "t"):
                raise ValueError(f"Unknown dimension {o!r} in `order`")
            if o in seen:
                raise ValueError(f"Duplicate dimension {o!r} in `order`")
            seen.add(o)
        if "f" not in seen or "t" not in seen:
            raise ValueError("Both frequency ('f') and time ('t') filtering are required")
        if "s" in seen and cov_mat_space is None:
            raise ValueError("A spatial covariance matrix is required for spatial filtering")

        self._order = order_list
        self._num_ofdm_symbols = self._pilot_pattern.num_ofdm_symbols
        self._num_effective_subcarriers = self._pilot_pattern.num_effective_subcarriers

        dev = cov_mat_freq.device
        rdtype = cov_mat_freq.real.dtype
        pilot_mask = self._build_pilot_mask(self._pilot_pattern)
        scatter = self._build_scatter_indices(pilot_mask)
        for col, name in enumerate(("_scatter_tx", "_scatter_st", "_scatter_p", "_scatter_sb", "_scatter_sc")):
            self.register_buffer(name, torch.tensor(scatter[:, col], dtype=torch.int64, device=dev), persistent=False)

        filters: list[nn.Module] = []
        for i, o in enumerate(order_list):
            last_step = i == len(order_list) - 1
            if o == "f":
                filt: nn.Module = _LMMSEEstimator1D(pilot_mask, cov_mat_freq, last_step=last_step)
                pilot_mask = self._update_pilot_mask_interp(pilot_mask)
            elif o == "t":
                pm_t = np.transpose(pilot_mask, (0, 1, 3, 2))
                filt = _LMMSEEstimator1D(pm_t, cov_mat_time, last_step=last_step)
                pilot_mask = np.transpose(self._update_pilot_mask_interp(pm_t), (0, 1, 3, 2))
            else:
                assert cov_mat_space is not None
                filt = _SpatialLMMSEEstimator1D(cov_mat_space, last_step=last_step)
            filters.append(filt)
            self.register_buffer(
                f"_err_var_mask_{i}",
                torch.tensor(pilot_mask == 1, dtype=rdtype, device=dev),
                persistent=False,
            )

        self._filters = nn.ModuleList(filters)

    @staticmethod
    def _build_pilot_mask(pilot_pattern: PilotPattern) -> np.ndarray:
        mask = pilot_pattern.mask.cpu().numpy()
        pilots = pilot_pattern.pilots.cpu().numpy()
        num_tx, num_streams, num_sym, num_sc = mask.shape
        pilot_mask = np.zeros((num_tx, num_streams, num_sym, num_sc), dtype=np.int64)
        for tx, st in itertools.product(range(num_tx), range(num_streams)):
            p_i = 0
            for sb, sc in itertools.product(range(num_sym), range(num_sc)):
                if mask[tx, st, sb, sc] == 1:
                    pilot_mask[tx, st, sb, sc] = 1 if np.abs(pilots[tx, st, p_i]) > 0.0 else 2
                    p_i += 1
        return pilot_mask

    @staticmethod
    def _build_scatter_indices(pilot_mask: np.ndarray) -> np.ndarray:
        num_tx, num_streams, num_sym, num_sc = pilot_mask.shape
        rows = []
        for tx, st in itertools.product(range(num_tx), range(num_streams)):
            p_i = 0
            for sb, sc in itertools.product(range(num_sym), range(num_sc)):
                val = pilot_mask[tx, st, sb, sc]
                if val == 0:
                    continue
                if val == 1:
                    rows.append([tx, st, p_i, sb, sc])
                p_i += 1
        return np.array(rows, dtype=np.int64)

    @staticmethod
    def _update_pilot_mask_interp(pilot_mask: np.ndarray) -> np.ndarray:
        return np.where(np.any(pilot_mask == 1, axis=-1, keepdims=True), 1, pilot_mask)

    def _estimate_ls_at_pilot_locations(self, y_pilots: Tensor, no: float | Tensor) -> tuple[Tensor, Tensor]:
        return _estimate_ls_at_pilot_locations(y_pilots, no, self._pilot_pattern.pilots)

    def forward(self, y: Tensor, no: float | Tensor) -> tuple[Tensor, Tensor]:
        y_pilots = self._extract_pilots(y)
        h_ls, err_var_ls = self._estimate_ls_at_pilot_locations(y_pilots, no)

        out_shape = (*h_ls.shape[:-1], self._num_ofdm_symbols, self._num_effective_subcarriers)
        h_hat = h_ls.new_zeros(out_shape)
        err_var = err_var_ls.new_zeros(out_shape)

        h_hat[:, :, :, self._scatter_tx, self._scatter_st, self._scatter_sb, self._scatter_sc] = h_ls[
            :, :, :, self._scatter_tx, self._scatter_st, self._scatter_p
        ]
        err_var[:, :, :, self._scatter_tx, self._scatter_st, self._scatter_sb, self._scatter_sc] = err_var_ls[
            :, :, :, self._scatter_tx, self._scatter_st, self._scatter_p
        ]

        for i, (o, filt) in enumerate(zip(self._order, self._filters)):
            ev_mask = _expand_to_rank(
                getattr(self, f"_err_var_mask_{i}").to(dtype=err_var.dtype, device=err_var.device),
                err_var.dim(),
                0,
            )
            if o == "f":
                h_hat, err_var = filt(h_hat, err_var)
                err_var = err_var * ev_mask
            elif o == "t":
                h_hat, err_var = filt(
                    h_hat.permute(0, 1, 2, 3, 4, 6, 5),
                    err_var.permute(0, 1, 2, 3, 4, 6, 5),
                )
                h_hat = h_hat.permute(0, 1, 2, 3, 4, 6, 5)
                err_var = err_var.permute(0, 1, 2, 3, 4, 6, 5) * ev_mask
            else:
                h_hat, err_var = filt(
                    h_hat.permute(0, 1, 3, 4, 5, 6, 2),
                    err_var.permute(0, 1, 3, 4, 5, 6, 2),
                )
                h_hat = h_hat.permute(0, 1, 6, 2, 3, 4, 5)
                err_var = err_var.permute(0, 1, 6, 2, 3, 4, 5) * ev_mask

        return h_hat, err_var


def tdl_freq_cov_mat(
    model: str,
    subcarrier_spacing: float,
    fft_size: int,
    delay_spread: float,
    dtype: torch.dtype = torch.complex64,
    device: torch.device | str | None = None,
) -> Tensor:
    """Frequency covariance matrix `[fft_size, fft_size]` of a 3GPP TDL model (`"A"`–`"E"`)."""
    if model not in ("A", "B", "C", "D", "E"):
        raise ValueError("model must be one of: 'A', 'B', 'C', 'D', 'E'")
    params = _load_tdl_json(f"TDL-{model}.json", fixed_profile=False, spec_version="19.2")

    los = bool(params["los"])
    delays = np.asarray(params["delays"], dtype=np.float64) * delay_spread
    mean_powers = np.power(10.0, np.asarray(params["powers"], dtype=np.float64) / 10.0)
    if los:
        mean_powers[0] = mean_powers[0] + mean_powers[1]
        mean_powers = np.concatenate([mean_powers[:1], mean_powers[2:]], axis=0)
        delays = delays[1:]
    mean_powers = mean_powers / np.sum(mean_powers)

    n = np.arange(fft_size, dtype=np.float64)[None, :]
    phase = np.exp(-2j * np.pi * subcarrier_spacing * delays[:, None] * n)[:, :, None]
    cov_mat = np.sum(mean_powers[:, None, None] * (phase @ np.conj(phase).transpose(0, 2, 1)), axis=0)
    return torch.tensor(cov_mat, dtype=dtype, device=device)


def tdl_time_cov_mat(
    model: str,
    speed: float,
    carrier_frequency: float,
    ofdm_symbol_duration: float,
    num_ofdm_symbols: int,
    los_angle_of_arrival: float = math.acos(0.7),
    dtype: torch.dtype = torch.complex64,
    device: torch.device | str | None = None,
) -> Tensor:
    """Time covariance matrix `[num_ofdm_symbols, num_ofdm_symbols]` of a 3GPP TDL model (`"A"`–`"E"`)."""
    if model not in ("A", "B", "C", "D", "E"):
        raise ValueError("model must be one of: 'A', 'B', 'C', 'D', 'E'")
    params = _load_tdl_json(f"TDL-{model}.json", fixed_profile=False, spec_version="19.2")

    los = bool(params["los"])
    mean_powers = np.power(10.0, np.asarray(params["powers"], dtype=np.float64) / 10.0)
    mean_powers = mean_powers / np.sum(mean_powers)
    if los:
        los_power = float(mean_powers[0])
        nlos_power = float(np.sum(mean_powers[1:]))
    else:
        los_power = 0.0
        nlos_power = float(np.sum(mean_powers))

    doppler_spread = 2.0 * math.pi * speed / SPEED_OF_LIGHT * carrier_frequency
    idx = torch.arange(num_ofdm_symbols, dtype=torch.float64, device=device)
    exp_arg = doppler_spread * ofdm_symbol_duration * (idx[:, None] - idx[None, :])
    cov_nlos = torch.special.bessel_j0(exp_arg) * nlos_power

    if los:
        los_phase = exp_arg * math.cos(los_angle_of_arrival)
        cov_mat = torch.complex(cov_nlos + torch.cos(los_phase) * los_power, torch.sin(los_phase) * los_power)
    else:
        cov_mat = torch.complex(cov_nlos, torch.zeros_like(cov_nlos))
    return cov_mat.to(dtype=dtype)

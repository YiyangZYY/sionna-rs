"""CDM-aware PUSCH channel estimation for 5G NR.

Follows `sionna/phy/nr/pusch_channel_estimation.py` in Sionna 2.2.1 (kind a, plain PyTorch).
"""

import torch
from torch import Tensor

from sionna_rs.phy.ofdm import (
    BaseChannelInterpolator,
    LMMSEChannelEstimator,
    LSChannelEstimator,
    ResourceGrid,
)

__all__ = ["PUSCHLSChannelEstimator", "PUSCHLMMSEChannelEstimator"]


def _expand_to_rank(t: Tensor, target_rank: int, axis: int = -1) -> Tensor:
    diff = target_rank - t.dim()
    if diff <= 0:
        return t
    if axis == 0:
        return t.reshape((1,) * diff + tuple(t.shape))
    return t.reshape(tuple(t.shape) + (1,) * diff)


def _estimate_cdm_aware_ls_at_pilot_locations(
    y_pilots: Tensor,
    no: float | Tensor,
    pilots: Tensor,
    dmrs_length: int,
    num_dmrs_syms: int,
    num_pilots_per_dmrs_sym: int,
    num_cdm_groups_without_data: int,
) -> tuple[Tensor, Tensor]:
    """CDM/OCC-despreading LS channel estimation at PUSCH DMRS pilot positions."""
    pilots = pilots.to(device=y_pilots.device, dtype=y_pilots.dtype)
    pilot_mask = pilots.abs() > 0
    safe_pilots = torch.where(pilot_mask, pilots, torch.ones_like(pilots))
    h_ls = torch.where(pilot_mask, y_pilots / safe_pilots, torch.zeros_like(y_pilots))
    h_ls_shape = h_ls.shape

    rdtype = y_pilots.real.dtype
    no_t = (
        no.to(device=y_pilots.device, dtype=rdtype)
        if isinstance(no, Tensor)
        else torch.tensor(float(no), dtype=rdtype, device=y_pilots.device)
    )
    no_exp = _expand_to_rank(no_t, h_ls.dim(), axis=-1)
    pilots_exp = _expand_to_rank(pilots, h_ls.dim(), axis=0)
    mask_exp = pilots_exp.abs() > 0
    safe_exp = torch.where(mask_exp, pilots_exp, torch.ones_like(pilots_exp))
    err_var = torch.where(
        mask_exp, no_exp / safe_exp.abs().square(), torch.zeros_like(no_exp)
    ).expand(h_ls_shape).clone()

    h_hat = h_ls

    # Optional time-domain OCC despreading across adjacent double-symbol DMRS.
    if dmrs_length == 2:
        h_hat = h_hat.reshape(*h_ls_shape[:-1], num_dmrs_syms, num_pilots_per_dmrs_sym)
        h_avg = 0.5 * (h_hat[..., 0::2, :] + h_hat[..., 1::2, :])
        h_hat = h_avg.repeat_interleave(2, dim=-2).reshape(h_ls_shape)
        err_var = err_var * 0.5

    # Frequency-domain OCC despreading across adjacent pilot pairs in each CDM group.
    n = 2 * num_cdm_groups_without_data
    k = h_hat.shape[-1] // n
    h_hat = h_hat.reshape(*h_ls_shape[:-1], k, n)
    cond = h_hat.abs() > 0
    h_sum = h_hat.sum(dim=-1, keepdim=True) * 0.5
    h_hat = torch.where(cond, h_sum.repeat_interleave(n, dim=-1), torch.zeros_like(h_hat))
    h_hat = h_hat.reshape(h_ls_shape)
    err_var = err_var * 0.5

    return h_hat, err_var


class PUSCHLSChannelEstimator(LSChannelEstimator):
    """LS channel estimator for 5G NR PUSCH with CDM/OCC despreading."""

    def __init__(
        self,
        resource_grid: ResourceGrid,
        dmrs_length: int,
        dmrs_additional_position: int,
        num_cdm_groups_without_data: int,
        interpolation_type: str = "nn",
        interpolator: BaseChannelInterpolator | None = None,
    ) -> None:
        super().__init__(
            resource_grid,
            interpolation_type=interpolation_type,
            interpolator=interpolator,
        )
        self._dmrs_length = int(dmrs_length)
        self._dmrs_additional_position = int(dmrs_additional_position)
        self._num_cdm_groups_without_data = int(num_cdm_groups_without_data)
        self._num_dmrs_syms = self._dmrs_length * (self._dmrs_additional_position + 1)
        self._num_pilots_per_dmrs_sym = self._pilot_pattern.pilots.shape[-1] // self._num_dmrs_syms

    def estimate_at_pilot_locations(
        self, y_pilots: Tensor, no: float | Tensor
    ) -> tuple[Tensor, Tensor]:
        return _estimate_cdm_aware_ls_at_pilot_locations(
            y_pilots,
            no,
            self._pilot_pattern.pilots,
            self._dmrs_length,
            self._num_dmrs_syms,
            self._num_pilots_per_dmrs_sym,
            self._num_cdm_groups_without_data,
        )


class PUSCHLMMSEChannelEstimator(LMMSEChannelEstimator):
    """LMMSE channel estimator for 5G NR PUSCH with CDM/OCC despreading."""

    def __init__(
        self,
        resource_grid: ResourceGrid,
        dmrs_length: int,
        dmrs_additional_position: int,
        num_cdm_groups_without_data: int,
        cov_mat_time: Tensor,
        cov_mat_freq: Tensor,
        cov_mat_space: Tensor | None = None,
        order: str = "t-f",
    ) -> None:
        super().__init__(
            resource_grid,
            cov_mat_time=cov_mat_time,
            cov_mat_freq=cov_mat_freq,
            cov_mat_space=cov_mat_space,
            order=order,
        )
        self._dmrs_length = int(dmrs_length)
        self._dmrs_additional_position = int(dmrs_additional_position)
        self._num_cdm_groups_without_data = int(num_cdm_groups_without_data)
        self._num_dmrs_syms = self._dmrs_length * (self._dmrs_additional_position + 1)
        self._num_pilots_per_dmrs_sym = self._pilot_pattern.pilots.shape[-1] // self._num_dmrs_syms

    def _estimate_ls_at_pilot_locations(
        self, y_pilots: Tensor, no: float | Tensor
    ) -> tuple[Tensor, Tensor]:
        return _estimate_cdm_aware_ls_at_pilot_locations(
            y_pilots,
            no,
            self._pilot_pattern.pilots,
            self._dmrs_length,
            self._num_dmrs_syms,
            self._num_pilots_per_dmrs_sym,
            self._num_cdm_groups_without_data,
        )

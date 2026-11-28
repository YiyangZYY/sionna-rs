"""Inner-loop and outer-loop link adaptation (ILLA and OLLA).

Follows `sionna/sys/link_adaptation.py` in Sionna 2.2.1 (kind a, plain PyTorch):

- `InnerLoopLinkAdaptation`: selects the highest MCS index whose TBLER does not
  exceed `bler_target` (or the lowest available MCS if none meets the target);
- `OuterLoopLinkAdaptation`: maintains a per-user SINR offset adjusted on
  HARQ ACK/NACK feedback and delegates MCS selection to `InnerLoopLinkAdaptation`.
"""

from typing import Any

import torch
from torch import Tensor, nn

from sionna_rs._ops.sys import link_adaptation as _la_ops
from sionna_rs.phy.utils import (
    db_to_lin,
    find_true_position,
    insert_dims,
    lin_to_db,
    scalar_to_shaped_tensor,
)
from sionna_rs.sys.phy_abstraction import PHYAbstraction
from sionna_rs.sys.utils import is_scheduled_in_slot

__all__ = ["InnerLoopLinkAdaptation", "OuterLoopLinkAdaptation"]

Device = torch.device | str | None


def _to_python_float(value: float | int | Tensor) -> float:
    """Convert a scalar numeric value or 0-D tensor to a Python float."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, Tensor):
        return float(value.detach().cpu().item())
    return float(value)


def _validate_bler_target(value: float | int | Tensor) -> float:
    """Require a BLER target strictly inside `(0, 1)`."""
    val = _to_python_float(value)
    if not 0.0 < val < 1.0:
        raise ValueError("'bler_target' must satisfy 0 < bler_target < 1")
    return val


def _validate_offset_bounds(offset_min: float, offset_max: float) -> None:
    """Require `offset_min <= offset_max`."""
    if offset_min > offset_max:
        raise ValueError("'offset_min' must not exceed 'offset_max'")


# ---------------------------------------------------------------------------
# Inner-loop link adaptation (ILLA)


class InnerLoopLinkAdaptation(nn.Module):
    """Inner-loop link adaptation (ILLA).

    Selects the highest available MCS whose TBLER does not exceed `bler_target`:

        max { MCS : TBLER(MCS, SINR_eff) <= bler_target }

    Falls back to the lowest available MCS if no MCS meets the target, and
    assigns `fill_mcs_value` to unscheduled users.
    """

    def __init__(
        self,
        phy_abstraction: PHYAbstraction | None = None,
        bler_target: float = 0.1,
        fill_mcs_value: int = 0,
        dtype: torch.dtype = torch.float32,
        device: Device = None,
    ) -> None:
        super().__init__()
        if phy_abstraction is None:
            phy_abstraction = PHYAbstraction(dtype=dtype, device=device)

        self._phy_abstraction = phy_abstraction
        self.register_buffer(
            "_fill_mcs_value",
            torch.tensor(fill_mcs_value, dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "_bler_target",
            torch.tensor(_validate_bler_target(bler_target), dtype=dtype, device=device),
        )

    @property
    def dtype(self) -> torch.dtype:
        return self._bler_target.dtype

    @property
    def device(self) -> torch.device:
        return self._bler_target.device

    @property
    def phy_abstraction(self) -> PHYAbstraction:
        """Read-only `PHYAbstraction` instance used to evaluate TBLER."""
        return self._phy_abstraction

    @property
    def bler_target(self) -> Tensor:
        """Get/set the BLER target."""
        return self._bler_target

    @bler_target.setter
    def bler_target(self, value: float | Tensor) -> None:
        self._bler_target = torch.tensor(
            _validate_bler_target(value), dtype=self.dtype, device=self.device
        )

    def forward(
        self,
        sinr: Tensor | None = None,
        sinr_eff: Tensor | None = None,
        num_allocated_re: Tensor | None = None,
        mcs_table_index: int | Tensor = 1,
        mcs_category: int | Tensor = 0,
        return_lowest_available_mcs: bool = False,
        **kwargs: Any,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Select optimal MCS index `[..., num_ut]` for each user."""
        if not (
            (sinr is not None)
            ^ ((sinr_eff is not None) and (num_allocated_re is not None))
        ):
            raise ValueError(
                "Exactly one of 'sinr' or the pair "
                "('sinr_eff', 'num_allocated_re') is required as input"
            )

        num_mcs = self._phy_abstraction.bler_table_interp.shape[2]
        ut_is_scheduled = is_scheduled_in_slot(
            sinr=sinr, num_allocated_re=num_allocated_re
        )

        if sinr is not None:
            sinr = sinr.to(self.dtype)
            batch_dims = list(sinr.shape[:-4])
            num_ut = sinr.shape[-2]
        else:
            sinr_eff = sinr_eff.to(self.dtype)
            batch_dims = list(sinr_eff.shape[:-1])
            num_ut = sinr_eff.shape[-1]

        dev = self.device

        # Tile inputs across all candidate MCS indices: [..., num_mcs, num_ut]
        mcs_index_all = torch.arange(num_mcs, dtype=torch.int32, device=dev)
        mcs_index_all = insert_dims(mcs_index_all, len(batch_dims), axis=0).unsqueeze(-1)
        mcs_index_all = mcs_index_all.expand(*batch_dims, num_mcs, num_ut)

        mcs_table_index_tiled = scalar_to_shaped_tensor(
            mcs_table_index, torch.int32, batch_dims + [num_ut], device=dev
        )
        mcs_table_index_tiled = mcs_table_index_tiled.unsqueeze(-2).expand(
            *batch_dims, num_mcs, num_ut
        )

        mcs_category_tiled = scalar_to_shaped_tensor(
            mcs_category, torch.int32, batch_dims + [num_ut], device=dev
        )
        mcs_category_tiled = mcs_category_tiled.unsqueeze(-2).expand(
            *batch_dims, num_mcs, num_ut
        )

        if num_allocated_re is not None:
            num_allocated_re = num_allocated_re.to(torch.int32)
            num_allocated_re_tiled = num_allocated_re.unsqueeze(-2).expand(
                *batch_dims, num_mcs, num_ut
            )
        else:
            num_allocated_re_tiled = None

        if sinr is not None:
            # [..., num_mcs, num_ofdm_symbols, num_subcarriers, num_ut, num_streams_per_ut]
            sinr_tiled = sinr.unsqueeze(-5).expand(
                *batch_dims, num_mcs, *sinr.shape[-4:]
            )
            sinr_eff_tiled = None
        else:
            sinr_tiled = None
            sinr_eff_tiled = sinr_eff.unsqueeze(-2).expand(*batch_dims, num_mcs, num_ut)

        # Evaluate TBLER for every candidate MCS: [..., num_mcs, num_ut]
        *_, tbler_per_mcs, _ = self._phy_abstraction(
            mcs_index_all,
            sinr=sinr_tiled,
            sinr_eff=sinr_eff_tiled,
            num_allocated_re=num_allocated_re_tiled,
            mcs_table_index=mcs_table_index_tiled,
            mcs_category=mcs_category_tiled,
            check_mcs_index_validity=False,
            **kwargs,
        )

        # Highest MCS with TBLER <= bler_target (+inf rows are excluded automatically)
        if not tbler_per_mcs.requires_grad and _la_ops.runs(tbler_per_mcs):
            re_mask = (
                num_allocated_re
                if num_allocated_re is not None
                else ut_is_scheduled.to(torch.int32)
            )
            mcs_index, lowest_available_mcs = _la_ops.illa_select(
                tbler_per_mcs,
                re_mask,
                bler_target=self._bler_target,
                fill_mcs_value=self._fill_mcs_value,
            )
        else:
            mcs_index = find_true_position(
                tbler_per_mcs <= self._bler_target,
                side="last",
                axis=-2,
            )
            lowest_available_mcs = find_true_position(
                (tbler_per_mcs >= 0) & (tbler_per_mcs <= 1),
                side="first",
                axis=-2,
            )

            mcs_index = torch.where(mcs_index != -1, mcs_index, lowest_available_mcs)
            mcs_index = torch.where(ut_is_scheduled, mcs_index, self._fill_mcs_value)

        if return_lowest_available_mcs:
            return mcs_index, lowest_available_mcs
        return mcs_index


# ---------------------------------------------------------------------------
# Outer-loop link adaptation (OLLA)


class OuterLoopLinkAdaptation(nn.Module):
    """Outer-loop link adaptation (OLLA).

    Maintains a per-user SINR offset `offset` [dB] updated on HARQ feedback:
    - ACK (`harq_feedback == 1`): `offset -= delta_down`
    - NACK (`harq_feedback == 0`): `offset += delta_up`
    - missing (`harq_feedback == -1`): unchanged

    where `delta_down = delta_up * bler_target / (1 - bler_target)`, clamped
    to `[offset_min, offset_max]`. MCS selection delegates to
    `InnerLoopLinkAdaptation` using `sinr_eff_db_last - offset`.
    """

    def __init__(
        self,
        phy_abstraction: PHYAbstraction,
        num_ut: int,
        bler_target: float = 0.1,
        delta_up: float = 1.0,
        batch_size: int | list[int] | None = None,
        sinr_eff_init: float | Tensor = 1.0,
        sinr_eff_init_fill: float = 1.0,
        offset_min: float = -20.0,
        offset_max: float = 20.0,
        dtype: torch.dtype = torch.float32,
        device: Device = None,
    ) -> None:
        super().__init__()
        if sinr_eff_init_fill <= 0:
            raise ValueError("'sinr_eff_init_fill' must be positive")

        if batch_size is None:
            batch_size_list: list[int] = []
        elif not isinstance(batch_size, list):
            batch_size_list = [batch_size]
        else:
            batch_size_list = list(batch_size)

        bler_target_val = _validate_bler_target(bler_target)
        delta_up_val = _to_python_float(delta_up)
        if delta_up_val <= 0:
            raise ValueError("'delta_up' must be positive")
        offset_min_val = _to_python_float(offset_min)
        offset_max_val = _to_python_float(offset_max)
        _validate_offset_bounds(offset_min_val, offset_max_val)

        self._dtype = dtype
        self._batch_size = batch_size_list
        self._num_ut = num_ut
        self._phy_abstraction = phy_abstraction
        self._illa = InnerLoopLinkAdaptation(
            phy_abstraction, bler_target=bler_target_val, dtype=dtype, device=device
        )

        # Store scalar parameters as Python floats for torch.compile friendliness.
        self._bler_target_value = bler_target_val
        self._delta_up_value = delta_up_val
        self._delta_down_value = self._get_delta_down_value()
        self._offset_min_value = offset_min_val
        self._offset_max_value = offset_max_val

        shape = self._batch_size + [self._num_ut]
        sinr_eff_init_tensor = scalar_to_shaped_tensor(
            sinr_eff_init, dtype, shape, device=device
        )
        sinr_eff_init_fill_db = lin_to_db(
            torch.tensor(sinr_eff_init_fill, dtype=dtype, device=device),
            dtype=dtype,
            device=device,
        )
        self._sinr_eff_db_last = torch.where(
            sinr_eff_init_tensor > 0,
            lin_to_db(sinr_eff_init_tensor, dtype=dtype, device=device),
            sinr_eff_init_fill_db,
        )
        self._offset = torch.zeros(shape, dtype=dtype, device=device)

    def _get_delta_down_value(self) -> float:
        return (
            self._delta_up_value
            * self._bler_target_value
            / (1.0 - self._bler_target_value)
        )

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def device(self) -> torch.device:
        return self._offset.device

    def reset(
        self,
        sinr_eff_init: float | Tensor = 1.0,
        sinr_eff_init_fill: float = 0.1,
    ) -> None:
        """Reset `sinr_eff_db_last` and `offset`."""
        dev = self._sinr_eff_db_last.device
        shape = self._batch_size + [self._num_ut]
        sinr_eff_init_tensor = scalar_to_shaped_tensor(
            sinr_eff_init, self.dtype, shape, device=dev
        )
        sinr_eff_init_fill_db = lin_to_db(
            torch.tensor(sinr_eff_init_fill, dtype=self.dtype, device=dev),
            dtype=self.dtype,
            device=dev,
        )
        self._sinr_eff_db_last = torch.where(
            sinr_eff_init_tensor > 0,
            lin_to_db(sinr_eff_init_tensor, dtype=self.dtype, device=dev),
            sinr_eff_init_fill_db,
        )
        self._offset = torch.zeros_like(self._offset)

    @property
    def offset(self) -> Tensor:
        """Read-only per-user effective SINR offset [dB]."""
        return self._offset

    @property
    def offset_max(self) -> float:
        """Get/set the maximum `offset` value [dB]."""
        return self._offset_max_value

    @offset_max.setter
    def offset_max(self, value: float) -> None:
        val = _to_python_float(value)
        _validate_offset_bounds(self._offset_min_value, val)
        self._offset_max_value = val

    @property
    def offset_min(self) -> float:
        """Get/set the minimum `offset` value [dB]."""
        return self._offset_min_value

    @offset_min.setter
    def offset_min(self, value: float) -> None:
        val = _to_python_float(value)
        _validate_offset_bounds(val, self._offset_max_value)
        self._offset_min_value = val

    @property
    def bler_target(self) -> float:
        """Get/set the BLER target."""
        return self._bler_target_value

    @bler_target.setter
    def bler_target(self, value: float) -> None:
        self._bler_target_value = _validate_bler_target(value)
        self._delta_down_value = self._get_delta_down_value()
        self._illa.bler_target = self._bler_target_value

    @property
    def sinr_eff_db_last(self) -> Tensor:
        """Get/set the last observed effective SINR [dB] for each user."""
        return self._sinr_eff_db_last

    @sinr_eff_db_last.setter
    def sinr_eff_db_last(self, value: Tensor) -> None:
        self._sinr_eff_db_last = value.to(dtype=self.dtype)

    @property
    def delta_down(self) -> float:
        """Read-only decrement applied to `offset` on ACK."""
        return self._delta_down_value

    @property
    def delta_up(self) -> float:
        """Get/set the increment applied to `offset` on NACK."""
        return self._delta_up_value

    @delta_up.setter
    def delta_up(self, value: float) -> None:
        val = _to_python_float(value)
        if val <= 0:
            raise ValueError("'delta_up' must be positive")
        self._delta_up_value = val
        self._delta_down_value = self._get_delta_down_value()

    def forward(
        self,
        num_allocated_re: Tensor,
        harq_feedback: Tensor | None = None,
        sinr_eff: Tensor | None = None,
        mcs_table_index: int | Tensor = 1,
        mcs_category: int | Tensor = 0,
    ) -> Tensor:
        """Update OLLA state and select the MCS index `[..., num_ut]`."""
        shape = list(num_allocated_re.shape)
        dev = self.device

        if harq_feedback is None:
            harq_feedback = torch.full(shape, -1, dtype=torch.int32, device=dev)
        else:
            harq_feedback = harq_feedback.to(dtype=torch.int32)

        if sinr_eff is None:
            sinr_eff = torch.zeros(shape, dtype=self.dtype, device=dev)
        else:
            sinr_eff = sinr_eff.to(dtype=self.dtype)

        num_allocated_re = num_allocated_re.to(dtype=torch.int32)
        mcs_table_index_t = scalar_to_shaped_tensor(
            mcs_table_index, torch.int32, shape, device=dev
        )
        mcs_category_t = scalar_to_shaped_tensor(
            mcs_category, torch.int32, shape, device=dev
        )

        # Update effective SINR offset and last observed effective SINR [dB]
        if (
            not sinr_eff.requires_grad
            and not self._offset.requires_grad
            and _la_ops.runs(self._offset)
        ):
            self._offset, self._sinr_eff_db_last, sinr_eff_offset = _la_ops.olla_update(
                self._offset,
                harq_feedback.to(device=dev),
                sinr_eff.to(device=dev),
                self._sinr_eff_db_last,
                delta_up=self._delta_up_value,
                delta_down=self._delta_down_value,
                offset_min=self._offset_min_value,
                offset_max=self._offset_max_value,
            )
        else:
            new_offset = torch.where(
                harq_feedback == 1,
                self._offset - self._delta_down_value,
                torch.where(
                    harq_feedback == 0,
                    self._offset + self._delta_up_value,
                    self._offset,
                ),
            )
            self._offset = torch.clamp(
                new_offset, self._offset_min_value, self._offset_max_value
            )

            self._sinr_eff_db_last = torch.where(
                sinr_eff > 0,
                lin_to_db(sinr_eff, dtype=self.dtype, device=dev),
                self._sinr_eff_db_last,
            )

            sinr_eff_offset = db_to_lin(
                self._sinr_eff_db_last - self._offset,
                dtype=self.dtype,
                device=dev,
            )
        return self._illa(
            sinr_eff=sinr_eff_offset,
            num_allocated_re=num_allocated_re,
            mcs_table_index=mcs_table_index_t,
            mcs_category=mcs_category_t,
            return_lowest_available_mcs=False,
        )

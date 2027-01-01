"""Effective SINR computation for link-to-system mapping.

Follows `sionna/sys/effective_sinr.py` in Sionna 2.2.1 (kind a, plain PyTorch):

- `EffectiveSINR`: abstract `torch.nn.Module` interface for mapping per-RE SINR
  tensors to scalar per-user or per-stream effective SINR;
- `EESM`: Exponential Effective SINR Mapping, loading default calibration betas
  from `data/esm_params/eesm_beta_table.json`.
"""

import json
import warnings
from abc import ABC, abstractmethod
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from sionna_rs._ops.sys import effective_sinr as _eesm_ops
from sionna_rs.phy.utils import (
    DeepUpdateDict,
    db_to_lin,
    dict_keys_to_int,
    expand_to_rank,
    gather_from_batched_indices,
    scalar_to_shaped_tensor,
    to_list,
)

__all__ = ["EffectiveSINR", "EESM"]

Device = torch.device | str | None
_DEFAULT_BETA_TABLE = (
    Path(__file__).resolve().parent / "data" / "esm_params" / "eesm_beta_table.json"
)


def _check_values_in(value: Tensor, choices: list[int], message: str) -> None:
    """Validate that every element of `value` belongs to `choices` (compile-safe)."""
    predicate = value == choices[0]
    for choice in choices[1:]:
        predicate |= value == choice
    cond = torch.all(predicate)
    if torch.compiler.is_compiling():
        # pylint: disable-next=protected-access
        torch._assert_async(cond, message)
    elif not bool(cond):
        raise ValueError(message)


class EffectiveSINR(nn.Module, ABC):
    """Abstract base module for mapping per-RE SINR to effective SINR.

    Inputs to `forward`:
    - `sinr`: `[..., num_ofdm_symbols, num_subcarriers, num_ut, num_streams_per_ut]`
      post-equalization linear SINR (0 indicates an unused resource element);
    - `mcs_index`, `mcs_table_index`, `mcs_category`: `[..., num_ut]` (optional);
    - `per_stream`: if `True`, aggregate across OFDM symbols and subcarriers only
      (`[..., num_ut, num_streams_per_ut]`); otherwise also across streams (`[..., num_ut]`).
    """

    def calibrate(self) -> None:
        """Optional calibration hook for subclasses (no-op by default)."""

    @abstractmethod
    def forward(
        self,
        sinr: Tensor,
        mcs_index: Tensor | None = None,
        mcs_table_index: Tensor | None = None,
        mcs_category: Tensor | None = None,
        per_stream: bool = False,
        **kwargs: Any,
    ) -> Tensor:
        """Compute effective SINR in linear scale."""


class EESM(EffectiveSINR):
    """Exponential Effective SINR Mapping (EESM).

    For used (positive-SINR) resource elements `R_u` of user `u`:

        SINR_eff_u = -beta_u * log( (1 / |R_u|) * sum_{r in R_u} exp(-SINR_{u,r} / beta_u) )

    clamped to `[10^(sinr_eff_min_db/10), 10^(sinr_eff_max_db/10)]`. Users or
    streams with no used resources (`|R_u| == 0`) receive exactly 0.
    """

    def __init__(
        self,
        load_beta_table_from: str | list[str] = "default",
        sinr_eff_min_db: float = -30.0,
        sinr_eff_max_db: float = 30.0,
        dtype: torch.dtype = torch.float32,
        device: Device = None,
    ) -> None:
        super().__init__()
        self._init_dtype = dtype
        self._init_device = device

        self.register_buffer(
            "_sinr_eff_min", db_to_lin(sinr_eff_min_db, dtype=dtype, device=device)
        )
        self.register_buffer(
            "_sinr_eff_max", db_to_lin(sinr_eff_max_db, dtype=dtype, device=device)
        )
        self._beta_table: dict | None = None
        self.register_buffer("_beta_tensor", None)

        if load_beta_table_from == "default":
            self.beta_table_filenames = str(_DEFAULT_BETA_TABLE)
        else:
            self.beta_table_filenames = load_beta_table_from

    @property
    def dtype(self) -> torch.dtype:
        return self._beta_tensor.dtype if self._beta_tensor is not None else self._init_dtype

    @property
    def device(self) -> torch.device | str | None:
        return self._beta_tensor.device if self._beta_tensor is not None else self._init_device

    @property
    def beta_table(self) -> dict:
        """Read-only mapping `beta_table['index'][mcs_table_index][mcs]`."""
        return self._beta_table

    @property
    def beta_tensor(self) -> Tensor:
        """Read-only `[n_tables, n_mcs]` tensor of EESM beta parameters."""
        return self._beta_tensor

    @property
    def beta_table_filenames(self) -> list[str]:
        """List of JSON file paths loaded into `beta_table`."""
        return self._beta_table_filenames

    @beta_table_filenames.setter
    def beta_table_filenames(self, value: str | list[str]) -> None:
        self._beta_table_filenames = to_list(value)
        self._beta_table = DeepUpdateDict({})
        for filename in self._beta_table_filenames:
            try:
                with open(filename, "r", encoding="utf-8") as file:
                    subtable = json.load(file, object_hook=dict_keys_to_int)
                    self._beta_table.deep_update(subtable)
            except FileNotFoundError:
                warnings.warn(
                    f"EESM beta parameters file '{filename}' does not exist. Skipping...",
                    UserWarning,
                    stacklevel=2,
                )

        if self._beta_table == {}:
            raise ValueError("No EESM beta parameter table found.")

        self.validate_beta_table()

        table_idx_vec = list(self._beta_table["index"].keys())
        n_mcs_vec = [len(self._beta_table["index"][idx]) for idx in table_idx_vec]
        beta_arr = np.zeros([max(table_idx_vec), max(n_mcs_vec)])
        for table_idx in table_idx_vec:
            mcs_vec = self._beta_table["index"][table_idx]
            beta_arr[table_idx - 1, : len(mcs_vec)] = mcs_vec

        self._beta_tensor = torch.tensor(beta_arr, dtype=self.dtype, device=self.device)

    def validate_beta_table(self) -> bool:
        """Validate the structure and values of `self.beta_table`."""
        if not isinstance(self._beta_table, dict):
            raise ValueError("Must be a dictionary")
        if not set(self._beta_table.keys()) >= {"index"}:
            raise ValueError("Key must be 'index'")
        for table_index, betas in self._beta_table["index"].items():
            if not isinstance(table_index, int) or table_index < 1:
                raise ValueError("EESM table indices must be positive integers")
            if not isinstance(betas, list):
                raise ValueError(
                    f"self.beta_table['index'][{table_index}] must be a list"
                )
            if len(betas) == 0:
                raise ValueError(
                    f"self.beta_table['index'][{table_index}] must be non-empty"
                )
            if any(
                isinstance(beta, bool)
                or not isinstance(beta, Real)
                or not np.isfinite(beta)
                or beta <= 0
                for beta in betas
            ):
                raise ValueError(
                    f"self.beta_table['index'][{table_index}] must contain "
                    "finite positive beta values"
                )
        return True

    def forward(
        self,
        sinr: Tensor,
        mcs_index: int | Tensor,
        mcs_table_index: int | Tensor = 1,
        mcs_category: int | Tensor | None = None,
        per_stream: bool = False,
        **kwargs: Any,
    ) -> Tensor:
        """Compute effective SINR using EESM."""
        sinr = sinr.to(dtype=self.dtype)
        dev = sinr.device
        num_ut = sinr.shape[-2]
        num_batch_dim = sinr.dim() - 4
        batch_dim = list(sinr.shape[:num_batch_dim])

        mcs_index = scalar_to_shaped_tensor(
            mcs_index, torch.int32, batch_dim + [num_ut], device=dev
        )
        mcs_table_index = scalar_to_shaped_tensor(
            mcs_table_index, torch.int32, batch_dim + [num_ut], device=dev
        )

        supported_table_indices = sorted(self._beta_table["index"].keys())
        _check_values_in(
            mcs_table_index,
            supported_table_indices,
            (
                "mcs_table_index must be in "
                f"{supported_table_indices} for the loaded EESM beta table. "
                "Pass sinr_eff and num_allocated_re to PHYAbstraction to bypass "
                "EESM, or supply a custom beta table covering the requested "
                "indices."
            ),
        )
        # Default beta parameters are category-independent (shared across PUSCH/PDSCH).
        _ = mcs_category

        # [..., num_ofdm_symbols, num_subcarriers, num_ut, num_streams_per_ut]
        # -> [..., num_ut, num_streams_per_ut, num_ofdm_symbols, num_subcarriers]
        perm = list(range(num_batch_dim)) + [
            num_batch_dim + 2,
            num_batch_dim + 3,
            num_batch_dim,
            num_batch_dim + 1,
        ]
        sinr = sinr.permute(*perm)

        axis = (-2, -1) if per_stream else (-3, -2, -1)
        active = sinr > 0
        num_used_res = active.sum(dim=axis)

        # Guard negative MCS placeholders for unscheduled users before indexing.
        mcs_index = torch.clamp(mcs_index, min=0)
        idx = torch.stack([mcs_table_index - 1, mcs_index], dim=-1)
        beta_tensor = self._beta_tensor.to(device=dev)
        beta = gather_from_batched_indices(beta_tensor, idx).to(sinr.dtype)  # [..., num_ut]

        if per_stream:
            beta = beta.unsqueeze(-1).expand(num_used_res.shape)
        if sinr.numel() == 0:
            return sinr.sum(dim=axis)

        # EESM(x + c) = EESM(x) + c before clamping. Move the smallest
        # active value to at most beta so its exponential stays >= exp(-1).
        # Keep it positive since the native kernel treats zeros as unused.
        minimum = sinr.detach().masked_fill(~active, torch.inf).amin(dim=axis)
        minimum = minimum.masked_fill(num_used_res == 0, 0.).clamp_max(torch.finfo(sinr.dtype).max)
        floor = torch.minimum(minimum, beta)
        shifted = sinr - expand_to_rank(minimum, sinr.dim(), axis=-1)
        shifted = shifted + expand_to_rank(floor, sinr.dim(), axis=-1)
        shifted = shifted.masked_fill(~active, 0.)

        if not sinr.requires_grad and _eesm_ops.runs(sinr, beta):
            sinr_eff = _eesm_ops.eesm(
                shifted.flatten(start_dim=axis[0]), beta, 0., torch.finfo(sinr.dtype).max,
            )
        else:
            scaled = -shifted / expand_to_rank(beta, sinr.dim(), axis=-1)
            terms = scaled.exp().masked_fill(~active, 0.)
            mean = terms.sum(dim=axis) / num_used_res.clamp_min(1)
            sinr_eff = -beta * mean.clamp_min(torch.finfo(sinr.dtype).tiny).log()

        sinr_eff = minimum + (sinr_eff - floor)
        sinr_eff_min = self._sinr_eff_min.to(device=dev)
        sinr_eff_max = self._sinr_eff_max.to(device=dev)
        sinr_eff = torch.clamp(sinr_eff, sinr_eff_min, sinr_eff_max)

        # Unscheduled users or streams receive exactly 0 (below the clamp floor).
        return torch.where(num_used_res > 0, sinr_eff, torch.zeros_like(sinr_eff))

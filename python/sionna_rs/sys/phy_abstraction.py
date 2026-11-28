"""Physical layer abstraction for system-level simulations.

Follows `sionna/sys/phy_abstraction.py` in Sionna 2.2.1 (kind a, plain PyTorch):

- `PHYAbstraction`: loads and interpolates precomputed SINR-to-BLER tables on a
  fine `(CBS, SINR)` grid, maps per-RE SINR to effective SINR via `EESM`,
  computes BLER/TBLER and HARQ feedback, plots BLER tables, and generates new
  tables via Monte-Carlo simulations (`new_bler_table`).
"""

import datetime
import json
import logging
import os
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from sionna_rs._ops.sys import phy_abstraction as _phy_abs_ops
from sionna_rs.phy.nr.utils import CodedAWGNChannelNR, MCSDecoderNR, TransportBlockNR
from sionna_rs.phy.utils import (
    DeepUpdateDict,
    Interpolate,
    MCSDecoder,
    SingleLinkChannel,
    SplineGriddataInterpolation,
    TransportBlock,
    dict_keys_to_int,
    gather_from_batched_indices,
    lin_to_db,
    scalar_to_shaped_tensor,
    sim_ber,
    to_list,
)
from sionna_rs.sys.effective_sinr import EESM, EffectiveSINR

__all__ = ["PHYAbstraction"]

Device = torch.device | str | None

_DEFAULT_BLER_TABLES_DIR = Path(__file__).resolve().parent / "data" / "bler_tables"
_DEFAULT_BLER_TABLE_FILES = (
    "PUSCH_table1.json",
    "PUSCH_table2.json",
    "PDSCH_table1.json",
    "PDSCH_table2.json",
    "PDSCH_table3.json",
    "PDSCH_table4.json",
)


class PHYAbstraction(nn.Module):
    """Physical layer abstraction mapping per-RE SINR and MCS to BLER, TBLER,
    HARQ feedback, and successfully decoded information bits.

    When a requested `(category, table_index, mcs, cbs, sinr)` entry has no
    calibrated BLER curve, `get_bler` returns `+inf`, which propagates to
    `tbler = +inf` and yields a deterministic NACK (`harq_feedback = 0`).
    """

    def __init__(
        self,
        interp_fun: Interpolate | None = None,
        mcs_decoder_fun: MCSDecoder | None = None,
        transport_block_fun: TransportBlock | None = None,
        sinr_effective_fun: EffectiveSINR | None = None,
        load_bler_tables_from: str | list[str] = "default",
        snr_db_interp_min_max_delta: tuple[float, float, float] = (-5, 30.01, 0.1),
        cbs_interp_min_max_delta: tuple[int, int, int] = (24, 8448, 100),
        bler_interp_delta: float = 0.01,
        dtype: torch.dtype = torch.float32,
        device: Device = None,
        generator: torch.Generator | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self._init_dtype = dtype
        self._init_device = device
        self.generator = generator

        if interp_fun is None:
            interp_fun = SplineGriddataInterpolation()
        if mcs_decoder_fun is None:
            mcs_decoder_fun = MCSDecoderNR(device=device)
        if transport_block_fun is None:
            transport_block_fun = TransportBlockNR(device=device)
        if sinr_effective_fun is None:
            sinr_effective_fun = EESM(dtype=dtype, device=device)

        if not isinstance(interp_fun, Interpolate):
            raise ValueError(
                "interp_fun must be an instance of sionna_rs.phy.utils.Interpolate"
            )
        if not isinstance(mcs_decoder_fun, MCSDecoder):
            raise ValueError(
                "mcs_decoder_fun must be an instance of sionna_rs.phy.utils.MCSDecoder"
            )
        if not isinstance(transport_block_fun, TransportBlock):
            raise ValueError(
                "transport_block_fun must be a subclass of sionna_rs.phy.utils.TransportBlock"
            )
        if not isinstance(sinr_effective_fun, EffectiveSINR):
            raise ValueError(
                "sinr_effective_fun must be a subclass of sionna_rs.sys.EffectiveSINR"
            )

        self._kwargs = kwargs
        self._bler_table: DeepUpdateDict | None = None
        self.register_buffer("_bler_table_interp", None)
        self.register_buffer("_snr_table_interp", None)

        self._bler_interp_fun = interp_fun.struct
        self._snr_interp_fun = interp_fun.unstruct
        self._mcs_decoder_fun = mcs_decoder_fun
        self._transport_block_fun = transport_block_fun

        # Resolve TB information-bit accounting once so the compiled call path
        # does not need an isinstance guard.
        if isinstance(transport_block_fun, TransportBlockNR):
            self._transport_block_info = transport_block_fun.transport_block_size
        else:

            def _transport_block_info(
                modulation_order, target_coderate, num_coded_bits, **tb_kwargs
            ):
                cb_size, num_cb = transport_block_fun(
                    modulation_order, target_coderate, num_coded_bits, **tb_kwargs
                )
                return num_cb * cb_size, cb_size, num_cb

            self._transport_block_info = _transport_block_info

        self._sinr_effective_fun = sinr_effective_fun

        self._cbs_interp: np.ndarray | None = None
        self._snr_dbs_interp: np.ndarray | None = None
        self._blers_interp: np.ndarray | None = None

        if load_bler_tables_from == "default":
            self.bler_table_filenames = [
                str(_DEFAULT_BLER_TABLES_DIR / name)
                for name in _DEFAULT_BLER_TABLE_FILES
            ]
        else:
            self.bler_table_filenames = load_bler_tables_from

        self.snr_db_interp_min_max_delta = snr_db_interp_min_max_delta
        self.cbs_interp_min_max_delta = cbs_interp_min_max_delta
        self.bler_interp_delta = bler_interp_delta

    @property
    def dtype(self) -> torch.dtype:
        if self._bler_table_interp is not None:
            return self._bler_table_interp.dtype
        return self._init_dtype

    @property
    def device(self) -> torch.device | str | None:
        if self._bler_table_interp is not None:
            return self._bler_table_interp.device
        return self._init_device

    @staticmethod
    def load_table(filename: str) -> dict:
        """Load a BLER table from a JSON file with integer keys restored."""
        with open(filename, "r", encoding="utf-8") as file:
            return json.load(file, object_hook=dict_keys_to_int)

    # -------------------------------------------------------------------------
    # BLER tables and interpolation grids

    @property
    def bler_table_filenames(self) -> list[str]:
        """Paths to JSON files loaded into `bler_table`."""
        return self._bler_table_filenames

    @bler_table_filenames.setter
    def bler_table_filenames(self, value: str | list[str]) -> None:
        self._bler_table_filenames = to_list(value)
        self._bler_table = DeepUpdateDict({"category": {}})
        for filename in self._bler_table_filenames:
            try:
                with open(filename, "r", encoding="utf-8") as file:
                    subtable = json.load(file, object_hook=dict_keys_to_int)
                    self._bler_table.deep_update(
                        subtable, stop_at_keys=("CBS", "SNR_db")
                    )
            except FileNotFoundError:
                warnings.warn(
                    f"BLER table file '{filename}' does not exist. Skipping...",
                    UserWarning,
                    stacklevel=2,
                )
        if self._bler_table == {}:
            warnings.warn(
                "No BLER table found. You can generate them via "
                "PHYAbstraction.new_bler_table method.",
                UserWarning,
                stacklevel=2,
            )
        self.validate_bler_table()

    def _get_batch_size_interp_mat(self) -> list[int]:
        categories = list(self._bler_table["category"].keys())
        max_table_idx_list: list[int] = []
        max_mcs_list: list[int] = []
        for cat in categories:
            table_idx_list = list(self._bler_table["category"][cat]["index"].keys())
            max_table_idx_list.append(max(table_idx_list))
            for table_idx in table_idx_list:
                mcs_list = list(
                    self._bler_table["category"][cat]["index"][table_idx]["MCS"].keys()
                )
                max_mcs_list.append(max(mcs_list))
        if categories and max_table_idx_list and max_mcs_list:
            return [max(categories) + 1, max(max_table_idx_list), max(max_mcs_list) + 1]
        return [0, 0, 0]

    @property
    def bler_table(self) -> dict:
        """Read-only nested dictionary of raw simulated BLER tables."""
        return self._bler_table

    @property
    def bler_table_interp(self) -> Tensor:
        """Read-only `[n_categories, n_tables, n_mcs, n_cbs, n_snr]` interpolated BLER."""
        return self._bler_table_interp

    @property
    def snr_table_interp(self) -> Tensor:
        """Read-only `[n_categories, n_tables, n_mcs, n_cbs, n_bler]` interpolated SNR [dB]."""
        return self._snr_table_interp

    @property
    def snr_db_interp_min_max_delta(self) -> tuple[float, float, float]:
        """`(min, max, delta)` [dB] defining the SNR interpolation grid."""
        return self._snr_db_interp_min_max_delta

    @snr_db_interp_min_max_delta.setter
    def snr_db_interp_min_max_delta(self, value: tuple[float, float, float]) -> None:
        if hasattr(value, "__len__") and len(value) == 3:
            self._snr_db_interp_min_max_delta = value
        else:
            raise ValueError("snr_db_interp_min_max_delta must have length 3")
        self._snr_dbs_interp = np.arange(
            self._snr_db_interp_min_max_delta[0],
            self._snr_db_interp_min_max_delta[1],
            self._snr_db_interp_min_max_delta[2],
        )
        if self._bler_table is not None and self._cbs_interp is not None:
            self._interpolate_bler()

    @property
    def cbs_interp_min_max_delta(self) -> tuple[int, int, int]:
        """`(min, max, delta)` defining the code block size interpolation grid."""
        return self._cbs_interp_min_max_delta

    @cbs_interp_min_max_delta.setter
    def cbs_interp_min_max_delta(self, value: tuple[int, int, int]) -> None:
        if hasattr(value, "__len__") and len(value) == 3:
            self._cbs_interp_min_max_delta = value
        else:
            raise ValueError("cbs_interp_min_max_delta must have length 3")
        self._cbs_interp = np.arange(
            self._cbs_interp_min_max_delta[0],
            self._cbs_interp_min_max_delta[1],
            self._cbs_interp_min_max_delta[2],
        )
        if self._bler_table is not None:
            if self._blers_interp is not None:
                self._interpolate_snr()
            if self._snr_dbs_interp is not None:
                self._interpolate_bler()

    @property
    def bler_interp_delta(self) -> float:
        """Spacing of the BLER grid `[0, 1)` on which SNR is interpolated."""
        return self._bler_interp_delta

    @bler_interp_delta.setter
    def bler_interp_delta(self, value: float) -> None:
        self._bler_interp_delta = value
        self._blers_interp = np.arange(0, 1, self._bler_interp_delta)
        if self._bler_table is not None and self._cbs_interp is not None:
            self._interpolate_snr()

    # -------------------------------------------------------------------------
    # Grid quantization and BLER lookup

    def get_idx_from_grid(self, val: float | int | Tensor, which: str) -> Tensor:
        """Quantize a SINR [dB] or CBS value to its index in the interpolation grid."""
        if which not in ("snr", "cbs"):
            raise ValueError("which must be 'snr' or 'cbs'")
        if which == "snr":
            len_grid = len(self._snr_dbs_interp)
            min_max_delta = self._snr_db_interp_min_max_delta
        else:
            len_grid = len(self._cbs_interp)
            min_max_delta = self._cbs_interp_min_max_delta

        min_grid = min_max_delta[0]
        delta_grid = min_max_delta[2]
        val_t = torch.as_tensor(val, dtype=self.dtype, device=self.device)
        idx = torch.round((val_t - min_grid) / delta_grid).to(torch.int32)
        return torch.clamp(idx, 0, len_grid - 1)

    def get_bler(
        self,
        mcs_index: int | Tensor,
        mcs_table_index: int | Tensor,
        mcs_category: int | Tensor,
        cb_size: int | Tensor,
        snr_eff: float | int | Tensor,
    ) -> Tensor:
        """Look up interpolated BLER for `(category, table_index, mcs, cb_size, snr_eff)`.

        Missing table rows return `+inf`.
        """
        if not isinstance(snr_eff, Tensor):
            snr_eff = torch.tensor(snr_eff, dtype=self.dtype, device=self.device)
        snr_eff = snr_eff.to(dtype=self.dtype, device=self.device)
        shape = list(snr_eff.shape)

        mcs_category_t = scalar_to_shaped_tensor(
            mcs_category, torch.int32, shape, device=self.device
        )
        mcs_index_t = scalar_to_shaped_tensor(
            mcs_index, torch.int32, shape, device=self.device
        )
        mcs_table_index_t = scalar_to_shaped_tensor(
            mcs_table_index, torch.int32, shape, device=self.device
        )
        cb_size_t = scalar_to_shaped_tensor(
            cb_size, torch.int32, shape, device=self.device
        )

        snr_eff_db = lin_to_db(snr_eff, dtype=self.dtype, device=self.device)
        snr_db_idx = self.get_idx_from_grid(snr_eff_db, "snr")
        cbs_idx = self.get_idx_from_grid(cb_size_t.to(self.dtype), "cbs")

        idx = torch.stack(
            [mcs_category_t, mcs_table_index_t - 1, mcs_index_t, cbs_idx, snr_db_idx],
            dim=-1,
        )
        return gather_from_batched_indices(self._bler_table_interp, idx).to(self.dtype)

    # -------------------------------------------------------------------------
    # Forward pass

    def forward(
        self,
        mcs_index: Tensor,
        sinr: Tensor | None = None,
        sinr_eff: Tensor | None = None,
        num_allocated_re: Tensor | None = None,
        mcs_table_index: int | Tensor = 1,
        mcs_category: int | Tensor = 0,
        check_mcs_index_validity: bool = True,
        **kwargs: Any,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute `(num_decoded_bits, harq_feedback, sinr_eff, tbler, bler)`.

        Provide either `sinr` (`[..., num_ofdm_symbols, num_subcarriers, num_ut, num_streams_per_ut]`)
        or both `sinr_eff` (`[..., num_ut]`) and `num_allocated_re` (`[..., num_ut]`).
        """
        if not (
            (sinr is not None)
            ^ ((sinr_eff is not None) and (num_allocated_re is not None))
        ):
            raise ValueError(
                "Exactly one of 'sinr' or the pair "
                "('sinr_eff', 'num_allocated_re') is required as input"
            )

        if sinr is not None:
            # [..., num_ut]
            num_allocated_re = (sinr > 0).to(torch.int32).sum(dim=(-4, -3, -1))
            sinr_eff = self._sinr_effective_fun(
                sinr,
                mcs_index=mcs_index,
                mcs_table_index=mcs_table_index,
                mcs_category=mcs_category,
                per_stream=False,
                **kwargs,
            )
        else:
            sinr_eff = sinr_eff.to(self.dtype)
            num_allocated_re = num_allocated_re.to(torch.int32)

        dev = self.device if self.device is not None else sinr_eff.device
        ut_is_scheduled = num_allocated_re > 0  # [..., num_ut]

        modulation_order, target_coderate = self._mcs_decoder_fun(
            mcs_index,
            mcs_table_index,
            mcs_category,
            check_index_validity=check_mcs_index_validity,
            **kwargs,
        )
        num_coded_bits = modulation_order * num_allocated_re

        tb_size, cb_size, num_cb = self._transport_block_info(
            modulation_order, target_coderate, num_coded_bits, **kwargs
        )

        # Missing rows are +inf -> tbler=+inf -> deterministic NACK.
        if (
            self._bler_table_interp is not None
            and not sinr_eff.requires_grad
            and _phy_abs_ops.runs(sinr_eff, self._bler_table_interp.to(device=dev))
        ):
            snr_min, _, snr_delta = self._snr_db_interp_min_max_delta
            cbs_min, _, cbs_delta = self._cbs_interp_min_max_delta
            bler, tbler = _phy_abs_ops.phy_get_bler(
                mcs_index,
                mcs_category,
                cb_size,
                num_cb,
                sinr_eff,
                self._bler_table_interp.to(device=dev),
                snr_min=float(snr_min),
                snr_delta=float(snr_delta),
                cbs_min=float(cbs_min),
                cbs_delta=float(cbs_delta),
                mcs_table_index=mcs_table_index,
            )
        else:
            bler = self.get_bler(
                mcs_index, mcs_table_index, mcs_category, cb_size, sinr_eff
            )

            one = torch.tensor(1.0, dtype=bler.dtype, device=dev)
            tbler_finite = one - torch.pow(one - bler, num_cb.to(bler.dtype))
            # Preserve the +inf sentinel regardless of num_cb parity.
            tbler = torch.where(torch.isinf(bler), bler, tbler_finite)

        minus_one = torch.tensor(-1.0, dtype=bler.dtype, device=dev)
        bler = torch.where(ut_is_scheduled, bler, minus_one)
        tbler = torch.where(ut_is_scheduled, tbler, minus_one)

        # Prefer rand_like under torch.compile so symbolic shapes propagate.
        if torch.compiler.is_compiling():
            rnd = torch.rand_like(tbler)
        else:
            rnd = torch.rand(
                tbler.shape,
                dtype=self.dtype,
                device=dev,
                generator=self.generator,
            )
        harq_feedback = torch.where(
            rnd < tbler,
            torch.tensor(0, dtype=torch.int32, device=dev),
            torch.tensor(1, dtype=torch.int32, device=dev),
        )

        num_decoded_bits = harq_feedback * tb_size
        num_decoded_bits = torch.where(
            ut_is_scheduled,
            num_decoded_bits,
            torch.tensor(0, dtype=torch.int32, device=dev),
        )
        harq_feedback = torch.where(
            ut_is_scheduled,
            harq_feedback,
            torch.tensor(-1, dtype=torch.int32, device=dev),
        )

        return num_decoded_bits, harq_feedback, sinr_eff, tbler, bler

    # -------------------------------------------------------------------------
    # Interpolation and validation

    def _interpolate_bler(self) -> None:
        if self._bler_table is None:
            raise ValueError(
                "BLER table is not provided; Interpolation cannot be performed"
            )
        if self._cbs_interp is None:
            raise ValueError(
                "CBS interpolation grid is not provided; Interpolation cannot be performed"
            )

        interp_batch_size = self._get_batch_size_interp_mat()
        # [num_category, num_table_idx, num_mcs_index, num_cbs_interp, num_snr_interp]
        self._bler_table_interp_np = np.full(
            interp_batch_size + [len(self._cbs_interp), len(self._snr_dbs_interp)],
            np.inf,
        )

        for category in self._bler_table["category"]:
            for table_idx in self._bler_table["category"][category]["index"]:
                table_mcs = self._bler_table["category"][category]["index"][table_idx][
                    "MCS"
                ]
                for mcs in table_mcs:
                    cbs_vec = list(table_mcs[mcs]["CBS"].keys())
                    snr_vec = table_mcs[mcs]["SNR_db"]

                    bler_val = np.zeros((len(cbs_vec), len(snr_vec)))
                    for idx_cbs, cbs in enumerate(cbs_vec):
                        bler_val[idx_cbs, :] = table_mcs[mcs]["CBS"][cbs]["BLER"]

                    try:
                        bler_interp = self._bler_interp_fun(
                            bler_val,
                            cbs_vec,
                            snr_vec,
                            self._cbs_interp,
                            self._snr_dbs_interp,
                            **self._kwargs,
                        )
                    except ValueError as err:
                        warnings.warn(
                            f"SINR-to-BLER interpolation failed for "
                            f"category {category}, "
                            f"index {table_idx}, MCS {mcs}.\nError: {err}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        continue

                    bler_interp = np.clip(bler_interp, 0, 1)
                    self._bler_table_interp_np[
                        category, table_idx - 1, mcs, :, :
                    ] = bler_interp

        self._bler_table_interp = torch.tensor(
            self._bler_table_interp_np, dtype=self.dtype, device=self.device
        )

    def _interpolate_snr(self) -> None:
        if self._bler_table is None:
            raise ValueError(
                "BLER table is not provided; Interpolation cannot be performed"
            )
        if self._blers_interp is None:
            raise ValueError(
                "BLER interpolation grid is not provided; Interpolation cannot be performed"
            )

        interp_batch_size = self._get_batch_size_interp_mat()
        self._snr_table_interp_np = np.full(
            interp_batch_size + [len(self._cbs_interp), len(self._blers_interp)],
            np.inf,
        )

        for category in self._bler_table["category"]:
            for table_index in self._bler_table["category"][category]["index"]:
                table_mcs = self._bler_table["category"][category]["index"][
                    table_index
                ]["MCS"]
                for mcs in table_mcs:
                    snr_vec = table_mcs[mcs]["SNR_db"]
                    cbs_vec = list(table_mcs[mcs]["CBS"].keys())
                    snr_vec_tile = np.tile(snr_vec, len(cbs_vec))
                    cbs_vec_rep = np.repeat(cbs_vec, len(snr_vec))
                    bler_vec = [
                        bler
                        for cbs in cbs_vec
                        for bler in table_mcs[mcs]["CBS"][cbs]["BLER"]
                    ]
                    try:
                        snr_interp = self._snr_interp_fun(
                            snr_vec_tile,
                            cbs_vec_rep,
                            bler_vec,
                            self._cbs_interp,
                            self._blers_interp,
                            **self._kwargs,
                        )
                    except ValueError as err:
                        warnings.warn(
                            f"BLER-to-SINR interpolation failed for "
                            f"category {category}, "
                            f"index {table_index}, MCS {mcs}.\n"
                            f"Error message: {err}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        continue
                    self._snr_table_interp_np[
                        category, table_index - 1, mcs, :, :
                    ] = snr_interp

        self._snr_table_interp = torch.tensor(
            self._snr_table_interp_np, dtype=self.dtype, device=self.device
        )

    def validate_bler_table(self) -> bool:
        """Validate the nested dictionary structure of `self.bler_table`."""
        if not isinstance(self._bler_table, dict):
            raise ValueError("Must be a dictionary")

        if np.any(np.array(list(self._bler_table["category"].keys())) < 0):
            raise ValueError("Categories must be nonnegative integers")

        for _, bler_table_tmp in self._bler_table["category"].items():
            if set(bler_table_tmp.keys()) != {"index"}:
                raise ValueError("Key must be 'index'")

            if np.any(np.array(list(bler_table_tmp["index"].keys())) < 1):
                raise ValueError("Table indices must be positive integers")

            for table_index in bler_table_tmp["index"]:
                if set(bler_table_tmp["index"][table_index].keys()) != {"MCS"}:
                    raise ValueError("Key must be 'MCS'")

                if np.any(
                    np.array(list(bler_table_tmp["index"][table_index]["MCS"].keys()))
                    < 0
                ):
                    raise ValueError("MCS indices must be nonnegative integers")

                for mcs in bler_table_tmp["index"][table_index]["MCS"]:
                    if set(
                        bler_table_tmp["index"][table_index]["MCS"][mcs].keys()
                    ) != {"CBS", "SNR_db"}:
                        raise ValueError("Keys must be ['CBS', 'SNR_db']")

                    for cbs in bler_table_tmp["index"][table_index]["MCS"][mcs]["CBS"]:
                        if (
                            set(
                                bler_table_tmp["index"][table_index]["MCS"][mcs]["CBS"][
                                    cbs
                                ].keys()
                            )
                            != {"BLER"}
                        ):
                            raise ValueError("Keys must be 'BLER'")
        return True

    # -------------------------------------------------------------------------
    # Plotting and Monte-Carlo table generation

    def plot(
        self,
        plot_subset: str | dict = "all",
        show: bool = True,
        save_path: str | None = None,
    ) -> list[str]:
        """Visualize and/or save SINR-to-BLER curves from `self.bler_table`."""
        import matplotlib.pyplot as plt

        if self._bler_table is None:
            raise ValueError(
                "Plots cannot be produced as self.bler_table has not been loaded or computed"
            )

        if save_path is not None and not os.path.exists(save_path):
            os.makedirs(save_path)
            logging.info("\nCreated folder %s\n", save_path)

        fignames: list[str] = []
        if plot_subset == "all":
            plot_subset = self._bler_table

        for category, plot_subset_cat in plot_subset["category"].items():
            for table_index, plot_subset_cat_tab in plot_subset_cat["index"].items():
                for mcs in to_list(plot_subset_cat_tab["MCS"]):
                    try:
                        num_bits_per_symbol, coderate = self._mcs_decoder_fun(
                            mcs, table_index, category, **self._kwargs
                        )
                        if isinstance(num_bits_per_symbol, Tensor):
                            num_bits_per_symbol = num_bits_per_symbol.item()
                        if isinstance(coderate, Tensor):
                            coderate = coderate.item()
                    except (ValueError, AssertionError) as err:
                        print(
                            f"Invalid (category={category}, "
                            f"index={table_index}, "
                            f"MCS={mcs}) combination. \n"
                            f"Error message: {err}\n"
                            f"Skipping...\n"
                        )
                        continue

                    snr_shannon = 2 ** (num_bits_per_symbol * coderate) - 1
                    snr_shannon_db = 10 * np.log10(snr_shannon)

                    try:
                        snr_dbs = self._bler_table["category"][category]["index"][
                            table_index
                        ]["MCS"][mcs]["SNR_db"]

                        fig, ax = plt.subplots()
                        for cbs in self._bler_table["category"][category]["index"][
                            table_index
                        ]["MCS"][mcs]["CBS"]:
                            bler = self._bler_table["category"][category]["index"][
                                table_index
                            ]["MCS"][mcs]["CBS"][cbs]["BLER"]
                            ax.semilogy(snr_dbs, bler, label=f"code block size={cbs}")

                        ax.plot(
                            [snr_shannon_db] * 2,
                            ax.get_ylim(),
                            "--k",
                            label="SNR @capacity",
                        )
                        ax.set_title(
                            f"MCS index {mcs} (table category {category}, "
                            f"index {table_index})"
                        )
                        ax.legend()
                        ax.grid(True)
                        ax.set_xlabel("SNR [dB]")
                        ax.set_ylabel("BLER")

                        if save_path is not None:
                            figname = os.path.join(
                                save_path,
                                f"category{category}_table{table_index}_mcs{mcs}.png",
                            )
                            fig.savefig(figname)
                            fignames.append(figname)

                        if show:
                            plt.show()
                        plt.close(fig)
                    except KeyError as err:
                        print(
                            f"\nBLER for (category={category}, index="
                            f"{table_index}, MCS={mcs}) not available "
                            f"for plotting. Error message: {err}."
                            "\nSkipping..."
                        )

        return fignames

    def new_bler_table(
        self,
        snr_dbs: list[float] | np.ndarray,
        cb_sizes: list[int] | np.ndarray,
        sim_set: dict,
        channel: SingleLinkChannel | None = None,
        filename: str | None = None,
        write_mode: str = "w",
        batch_size: int = 1000,
        max_mc_iter: int = 100,
        target_bler: float | None = None,
        compile_mode: str | None = None,
        early_stop: bool = True,
        filename_log: str | None = None,
        verbose: bool = True,
    ) -> dict:
        """Simulate static SNR-to-BLER tables via Monte-Carlo and merge into `self.bler_table`."""

        def _log(msg: str, level: str = "info") -> None:
            if verbose:
                print(msg)
            if filename_log is not None:
                if level == "info":
                    logging.info(msg)
                elif level == "warning":
                    logging.warning(msg)
                elif level == "error":
                    logging.error(msg)
                else:
                    raise ValueError("unrecognized 'level' input")

        if channel is None:
            channel = CodedAWGNChannelNR(
                dtype=self.dtype, device=self.device, generator=self.generator
            )

        if not isinstance(channel, SingleLinkChannel):
            raise ValueError(
                "'channel' must be an instance of sionna_rs.phy.utils.SingleLinkChannel"
            )

        if filename_log is not None:
            logging.basicConfig(
                filename=filename_log,
                filemode="w",
                level=logging.INFO,
                format="%(asctime)s - %(levelname)s - %(message)s",
            )

        if write_mode not in ("a", "w"):
            raise ValueError(
                "'write_mode' must be either 'a' for appending to file or 'w' for rewriting"
            )

        snr_dbs = to_list(snr_dbs)
        cb_sizes = to_list(cb_sizes)

        if filename is not None and os.path.isfile(filename) and write_mode == "a":
            new_table = self.load_table(filename)
        else:
            new_table = {"category": {}}

        n_sims_tot = len(cb_sizes) * sum(
            len(sim_set["category"][cat]["index"][ti]["MCS"])
            for cat in sim_set["category"]
            for ti in sim_set["category"][cat]["index"]
        )

        _log(
            "\nBLER simulations started. "
            "\nTotal # (category, index, MCS, SINR) "
            f"points to simulate: {n_sims_tot}\n"
        )

        n_sims_done = 0
        time_start = time.time()

        for category, sim_set_cat in sim_set["category"].items():
            if category not in new_table["category"]:
                new_table["category"][category] = {"index": {}}

            for table_index, sim_set_tab in sim_set_cat["index"].items():
                if table_index not in new_table["category"][category]["index"]:
                    new_table["category"][category]["index"][table_index] = {"MCS": {}}

                for mcs in sim_set_tab["MCS"]:
                    try:
                        num_bits_per_symbol, coderate = self._mcs_decoder_fun(
                            mcs, table_index, category, **self._kwargs
                        )
                        if isinstance(num_bits_per_symbol, Tensor):
                            num_bits_per_symbol = num_bits_per_symbol.item()
                        if isinstance(coderate, Tensor):
                            coderate = coderate.item()
                    except (ValueError, AssertionError) as err:
                        _log(
                            f"Invalid (category={category}, "
                            f"index={table_index}, "
                            f"MCS={mcs}) combination. \n"
                            f"Error message: {err}\n"
                            f"Skipping...\n",
                            level="warning",
                        )
                        continue

                    ebno_dbs = [
                        x - 10 * np.log10(num_bits_per_symbol * coderate)
                        for x in snr_dbs
                    ]

                    n_sims_mcs = 0
                    for cbs in cb_sizes:
                        _log(
                            f"\nSimulating category={category}, "
                            f"index={table_index}, "
                            f"CBS={cbs}, MCS={mcs}...\n"
                        )

                        try:
                            channel.num_bits_per_symbol = num_bits_per_symbol
                            channel.num_info_bits = cbs
                            channel.target_coderate = coderate

                            mc_fun = (
                                torch.compile(channel, mode=compile_mode)
                                if compile_mode is not None
                                else channel
                            )
                            _, bler = sim_ber(
                                mc_fun,
                                ebno_dbs,
                                batch_size,
                                max_mc_iter,
                                soft_estimates=False,
                                early_stop=early_stop,
                                target_bler=target_bler,
                                forward_keyboard_interrupt=True,
                                verbose=verbose,
                                dtype=self.dtype,
                                device=self.device,
                            )

                            n_sims_mcs += 1
                            if n_sims_mcs == 1:
                                new_table["category"][category]["index"][table_index][
                                    "MCS"
                                ][mcs] = {"CBS": {}, "SNR_db": snr_dbs}

                            new_table["category"][category]["index"][table_index][
                                "MCS"
                            ][mcs]["CBS"][cbs] = {"BLER": bler.cpu().numpy().tolist()}

                            if filename is not None:
                                with open(filename, "w", encoding="utf-8") as file:
                                    json.dump(new_table, file, indent=6)
                                    _log(
                                        f"\nResults written in file "
                                        f"{os.path.abspath(filename)}\n"
                                    )

                        except (ValueError, RuntimeError) as err:
                            _log(
                                f"\nBER/BLER simulations failed for "
                                f"(category={category}, "
                                f"index={table_index}, "
                                f"CBS={cbs}, MCS={mcs})\n"
                                f"Error message: {err}\n"
                                f"Skipping...\n",
                                level="error",
                            )

                        n_sims_done += 1
                        progress = n_sims_done / n_sims_tot * 100
                        time_s = (time.time() - time_start) * (100 - progress) / progress
                        time_hms = str(datetime.timedelta(seconds=time_s)).split(
                            ".", maxsplit=1
                        )[0]
                        _log(
                            f"\nPROGRESS: {progress:.2f}%\n"
                            f"Estimated remaining time: "
                            f"{time_hms} [h:m:s]\n"
                        )

        _log("\nSimulations completed!\n")

        self._bler_table.deep_update(new_table, stop_at_keys=("CBS", "SNR_db"))
        self.validate_bler_table()

        if filename is not None:
            self._bler_table_filenames.append(filename)

        return new_table

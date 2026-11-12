"""OFDM resource grid, mapper, demapper and nulled-subcarrier remover.

Follows `ResourceGrid`, `ResourceGridMapper`, `ResourceGridDemapper` and
`RemoveNulledSubcarriers` in Sionna 2.2.1's `sionna/phy/ofdm/resource_grid.py`
(kind a, plain PyTorch). Plotting (`ResourceGrid.show`) is not ported yet.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn

from sionna_rs.phy.mimo.stream_management import StreamManagement
from sionna_rs.phy.ofdm.pilot_pattern import (
    EmptyPilotPattern,
    KroneckerPilotPattern,
    PilotPattern,
)

__all__ = [
    "ResourceGrid",
    "ResourceGridMapper",
    "ResourceGridDemapper",
    "RemoveNulledSubcarriers",
]


class ResourceGrid(nn.Module):
    """An OFDM resource grid spanning `num_ofdm_symbols` × `fft_size` REs.

    Subcarrier `0` is the lowest frequency (`-fft_size/2 * df` for even
    `fft_size`, `-(fft_size-1)/2 * df` for odd) and `dc_ind` is the DC carrier.
    """

    def __init__(self, num_ofdm_symbols: int, fft_size: int, subcarrier_spacing: float,
                 num_tx: int = 1, num_streams_per_tx: int = 1,
                 cyclic_prefix_length: int = 0,
                 num_guard_carriers: Sequence[int] = (0, 0),
                 dc_null: bool = False,
                 pilot_pattern: str | PilotPattern | None = None,
                 pilot_ofdm_symbol_indices: Sequence[int] | None = None,
                 dtype: torch.dtype = torch.complex64,
                 device: torch.device | str | None = None,
                 generator: torch.Generator | None = None):
        super().__init__()
        self._num_ofdm_symbols = int(num_ofdm_symbols)
        self._fft_size = int(fft_size)
        self._subcarrier_spacing = float(subcarrier_spacing)
        self._cyclic_prefix_length = int(cyclic_prefix_length)
        self._num_tx = int(num_tx)
        self._num_streams_per_tx = int(num_streams_per_tx)
        self._num_guard_carriers = np.asarray(num_guard_carriers, dtype=np.int64)
        self._num_guard_carriers_sum = int(np.sum(self._num_guard_carriers))
        self._dc_null = bool(dc_null)
        self._pilot_ofdm_symbol_indices = (
            list(pilot_ofdm_symbol_indices) if pilot_ofdm_symbol_indices is not None else None
        )
        self._dtype = dtype
        self._device = device
        self._generator = generator
        self._check_settings()
        self._pilot_pattern: PilotPattern | None = None
        self.pilot_pattern = pilot_pattern

    @property
    def cyclic_prefix_length(self) -> int:
        return self._cyclic_prefix_length

    @property
    def num_tx(self) -> int:
        return self._num_tx

    @property
    def num_streams_per_tx(self) -> int:
        return self._num_streams_per_tx

    @property
    def num_ofdm_symbols(self) -> int:
        return self._num_ofdm_symbols

    @property
    def num_resource_elements(self) -> int:
        return self._fft_size * self._num_ofdm_symbols

    @property
    def num_effective_subcarriers(self) -> int:
        return int(self._fft_size - int(self._dc_null) - self._num_guard_carriers_sum)

    @property
    def effective_subcarrier_ind(self) -> np.ndarray:
        gc_l, gc_r = int(self._num_guard_carriers[0]), int(self._num_guard_carriers[1])
        sc_ind = np.arange(gc_l, self._fft_size - gc_r)
        if self._dc_null:
            sc_ind = np.delete(sc_ind, self.dc_ind - gc_l)
        return sc_ind

    @property
    def num_data_symbols(self) -> int:
        return int(self.num_effective_subcarriers * self._num_ofdm_symbols - self.num_pilot_symbols)

    @property
    def num_pilot_symbols(self) -> int:
        return self.pilot_pattern.num_pilot_symbols

    @property
    def num_zero_symbols(self) -> int:
        return int((self._fft_size - self.num_effective_subcarriers) * self._num_ofdm_symbols)

    @property
    def num_guard_carriers(self) -> np.ndarray:
        return self._num_guard_carriers

    @property
    def dc_ind(self) -> int:
        return self._fft_size // 2

    @property
    def fft_size(self) -> int:
        return self._fft_size

    @property
    def subcarrier_spacing(self) -> float:
        return self._subcarrier_spacing

    @property
    def ofdm_symbol_duration(self) -> float:
        return (1.0 + self._cyclic_prefix_length / self._fft_size) / self._subcarrier_spacing

    @property
    def bandwidth(self) -> float:
        return self._fft_size * self._subcarrier_spacing

    @property
    def num_time_samples(self) -> int:
        return (self._fft_size + self._cyclic_prefix_length) * self._num_ofdm_symbols

    @property
    def dc_null(self) -> bool:
        return self._dc_null

    @property
    def pilot_pattern(self) -> PilotPattern:
        return self._modules["pilot_pattern"]

    @pilot_pattern.setter
    def pilot_pattern(self, value: str | PilotPattern | None) -> None:
        if value is None or value == "empty":
            pp: PilotPattern = EmptyPilotPattern(
                self._num_tx, self._num_streams_per_tx, self._num_ofdm_symbols,
                self.num_effective_subcarriers, dtype=self._dtype, device=self._device,
            )
        elif isinstance(value, PilotPattern):
            pp = value
        elif value == "kronecker":
            if self._pilot_ofdm_symbol_indices is None:
                raise ValueError("You must provide `pilot_ofdm_symbol_indices`.")
            pp = KroneckerPilotPattern(
                self, self._pilot_ofdm_symbol_indices, dtype=self._dtype,
                device=self._device, generator=self._generator,
            )
        else:
            raise ValueError(f"Unsupported pilot_pattern: {value!r}")
        self._pilot_pattern = pp
        self._modules["pilot_pattern"] = pp

    def _check_settings(self) -> None:
        if self._num_ofdm_symbols <= 0:
            raise ValueError("`num_ofdm_symbols` must be positive.")
        if self._fft_size <= 0:
            raise ValueError("`fft_size` must be positive.")
        if self._cyclic_prefix_length < 0:
            raise ValueError("`cyclic_prefix_length` must be nonnegative.")
        if self._cyclic_prefix_length > self._fft_size:
            raise ValueError("`cyclic_prefix_length` cannot be longer than `fft_size`.")
        if self._num_tx <= 0:
            raise ValueError("`num_tx` must be positive.")
        if self._num_streams_per_tx <= 0:
            raise ValueError("`num_streams_per_tx` must be positive.")
        if len(self._num_guard_carriers) != 2:
            raise ValueError("`num_guard_carriers` must have two elements.")
        if np.any(self._num_guard_carriers < 0):
            raise ValueError("`num_guard_carriers` must have nonnegative entries.")
        if self._num_guard_carriers_sum > self._fft_size - int(self._dc_null):
            raise ValueError("Total number of guard carriers cannot exceed `fft_size`.")
        if self._dc_null:
            if self._num_guard_carriers[0] > self.dc_ind:
                raise ValueError("Left guard carriers cannot include the DC subcarrier.")
            if self._num_guard_carriers[1] > self._fft_size - self.dc_ind - 1:
                raise ValueError("Right guard carriers cannot include the DC subcarrier.")
        if self.num_effective_subcarriers <= 0:
            raise ValueError("The resource grid must contain at least one effective subcarrier.")

    def build_type_grid(self) -> Tensor:
        """Returns `[num_tx, num_streams_per_tx, num_ofdm_symbols, fft_size]` `int32`
        with `0` = data, `1` = pilot, `2` = guard, `3` = DC."""
        mask = self.pilot_pattern.mask
        dev = mask.device
        lead = (self._num_tx, self._num_streams_per_tx, self._num_ofdm_symbols)
        gc_l = torch.full((*lead, int(self._num_guard_carriers[0])), 2, dtype=torch.int32, device=dev)
        gc_r = torch.full((*lead, int(self._num_guard_carriers[1])), 2, dtype=torch.int32, device=dev)
        dc = torch.full((*lead, int(self._dc_null)), 3, dtype=torch.int32, device=dev)
        split = self.dc_ind - int(self._num_guard_carriers[0])
        return torch.cat([gc_l, mask[..., :split], dc, mask[..., split:], gc_r], dim=-1)

    def show(self, tx_ind: int = 0, tx_stream_ind: int = 0):
        """Visualize the resource grid for a specific transmitter and stream."""
        import matplotlib.pyplot as plt
        from matplotlib import colors

        fig = plt.figure()
        ax = fig.add_subplot(111)
        data = self.build_type_grid()[tx_ind, tx_stream_ind].cpu().numpy()
        cmap = colors.ListedColormap([
            [60 / 256, 8 / 256, 72 / 256],
            [45 / 256, 91 / 256, 128 / 256],
            [45 / 256, 172 / 256, 111 / 256],
            [250 / 256, 228 / 256, 62 / 256],
        ])
        norm = colors.BoundaryNorm([0, 1, 2, 3, 4], cmap.N)
        img = ax.imshow(np.transpose(data), interpolation="nearest", origin="lower",
                        cmap=cmap, norm=norm, aspect="auto")
        cbar = fig.colorbar(img, ax=ax, ticks=[0.5, 1.5, 2.5, 3.5],
                            orientation="vertical", shrink=0.8)
        cbar.set_ticklabels(["Data", "Pilot", "Guard carrier", "DC carrier"])
        ax.set_title("OFDM Resource Grid")
        ax.set_ylabel("Subcarrier Index")
        ax.set_xlabel("OFDM Symbol")
        ax.set_xticks(range(0, data.shape[0]))
        return fig


class ResourceGridMapper(nn.Module):
    """Maps `[batch, num_tx, num_streams_per_tx, num_data_symbols]` data symbols
    and the grid's pilots onto `[batch, num_tx, num_streams_per_tx, num_ofdm_symbols, fft_size]`."""

    def __init__(self, resource_grid: ResourceGrid):
        super().__init__()
        self._resource_grid = resource_grid
        rg_type = resource_grid.build_type_grid()
        self._rg_shape = tuple(int(s) for s in rg_type.shape)
        self._rg_numel = int(rg_type.numel())
        flat = rg_type.flatten()
        self.register_buffer("_pilot_ind_flat", torch.nonzero(flat == 1, as_tuple=False).squeeze(-1),
                             persistent=False)
        self.register_buffer("_data_ind_flat", torch.nonzero(flat == 0, as_tuple=False).squeeze(-1),
                             persistent=False)

    def forward(self, inputs: Tensor) -> Tensor:
        batch = inputs.shape[0]
        dev = inputs.device
        pilot_template = torch.zeros(self._rg_numel, dtype=inputs.dtype, device=dev)
        if self._pilot_ind_flat.numel() > 0:
            pilots = self._resource_grid.pilot_pattern.pilots.reshape(-1).to(dtype=inputs.dtype,
                                                                             device=dev)
            pilot_template = pilot_template.scatter(0, self._pilot_ind_flat.to(dev), pilots)
        data_flat = inputs.reshape(batch, -1)
        template = pilot_template.unsqueeze(0).expand(batch, -1)
        data_ind = self._data_ind_flat.to(dev).unsqueeze(0).expand(batch, -1)
        return template.scatter(1, data_ind, data_flat).reshape(batch, *self._rg_shape)


class ResourceGridDemapper(nn.Module):
    """Extracts data-carrying resource elements from a received resource grid.

    Input: `[batch, num_rx, num_streams_per_rx, num_ofdm_symbols, fft_size]`
    (or with a trailing `data_dim`, e.g. LLRs).
    Output: `[batch, num_tx, num_streams_per_tx, num_data_symbols(, data_dim)]`.
    """

    def __init__(self, resource_grid: ResourceGrid, stream_management: StreamManagement):
        super().__init__()
        self._resource_grid = resource_grid
        self._stream_management = stream_management
        mask = resource_grid.pilot_pattern.mask
        dev = mask.device
        num_data = resource_grid.pilot_pattern.num_data_symbols
        flat_mask = mask.reshape(mask.shape[0], mask.shape[1], -1)
        data_ind = torch.argsort(flat_mask, dim=-1, stable=True)[..., :num_data]
        self.register_buffer("_data_ind", data_ind, persistent=False)
        self.register_buffer(
            "_eff_sc_ind",
            torch.as_tensor(resource_grid.effective_subcarrier_ind, dtype=torch.int64, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "_stream_ind",
            torch.as_tensor(stream_management.stream_ind, dtype=torch.int64, device=dev),
            persistent=False,
        )

    def forward(self, y: Tensor) -> Tensor:
        squeeze_last = y.dim() == 5
        if squeeze_last:
            y = y.unsqueeze(-1)
        dev = y.device
        batch = y.shape[0]
        data_dim = y.shape[5]
        # Strip nulled (guard + DC) subcarriers.
        y = torch.index_select(y, 4, self._eff_sc_ind.to(dev))
        # [batch, num_rx * num_streams_per_rx, num_ofdm, num_eff, data_dim]
        y = y.reshape(batch, -1, y.shape[3], y.shape[4], data_dim)
        # Reorder streams from RX order to TX order.
        y = torch.index_select(y, 1, self._stream_ind.to(dev))
        num_tx = self._stream_management.num_tx
        num_streams = self._stream_management.num_streams_per_tx
        # [batch, num_tx, num_streams, num_ofdm * num_eff, data_dim]
        y = y.reshape(batch, num_tx, num_streams, -1, data_dim)
        # Gather data-carrying positions.
        ind = self._data_ind.to(dev).unsqueeze(0).unsqueeze(-1).expand(batch, -1, -1, -1, data_dim)
        y = torch.gather(y, 3, ind)
        return y.squeeze(-1) if squeeze_last else y


class RemoveNulledSubcarriers(nn.Module):
    """Strips guard and DC subcarriers along the last axis of a resource grid."""

    def __init__(self, resource_grid: ResourceGrid):
        super().__init__()
        dev = resource_grid.pilot_pattern.mask.device
        self.register_buffer(
            "_sc_ind",
            torch.as_tensor(resource_grid.effective_subcarrier_ind, dtype=torch.int64, device=dev),
            persistent=False,
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return torch.index_select(inputs, -1, self._sc_ind.to(inputs.device))

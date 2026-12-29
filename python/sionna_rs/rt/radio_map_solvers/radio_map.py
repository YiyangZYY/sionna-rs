"""Base class for ray-traced radio maps.

Follows `RadioMap` in Sionna RT 2.2.1's
`sionna/rt/radio_map_solvers/radio_map.py`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from copy import copy
from typing import Self

import torch
from torch import Tensor

from sionna_rs.rt.radio_map_solvers.map_analysis import MapAnalysis
from sionna_rs.rt.utils.misc import dbm_to_watt


class RadioMap(MapAnalysis, ABC):
    """Base container for path gain, RSS, SINR, and cell association maps."""

    def __init__(self, scene) -> None:
        self._dtype = scene.dtype
        self._device = scene.device
        self._path_gain: Tensor | None = None
        txs = scene.transmitters
        self._tx_names = tuple(txs)
        # Stacking takes a differentiable snapshot in the same order as path_gain.
        self._tx_positions = torch.stack([
            tx.position.to(dtype=self.dtype, device=self.device) for tx in txs.values()
        ]) if txs else torch.empty((0, 3), dtype=self.dtype, device=self.device)
        powers_dbm = torch.stack([
            tx.power_dbm.to(dtype=self.dtype, device=self.device).reshape(()) for tx in txs.values()
        ]) if txs else torch.empty(0, dtype=self.dtype, device=self.device)
        self._tx_powers = dbm_to_watt(powers_dbm)
        self._noise = scene.thermal_noise_power

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def path_gain(self) -> Tensor:
        """Linear path gain `[num_tx, ...]`."""
        # Coverage-only solves need the grid, never the [TX, cells] tensor.
        if self._path_gain is None:
            shape = (self.num_tx, *self.cell_centers.shape[:-1])
            self._path_gain = torch.zeros(shape, dtype=self.dtype, device=self.device)
        return self._path_gain

    @property
    def tx_names(self) -> tuple[str, ...]:
        """Transmitter names in map row order at solve time."""
        return self._tx_names

    @property
    def num_tx(self) -> int:
        return len(self._tx_names)

    @property
    def tx_positions(self) -> Tensor:
        """Transmitter positions `[num_tx, 3]` [m] at solve time."""
        return self._tx_positions

    @property
    def tx_powers(self) -> Tensor:
        """Transmitter powers `[num_tx]` [W]."""
        return self._tx_powers

    @property
    def thermal_noise_power(self) -> float:
        """Noise [W] at solve time, independent of subsequent scene changes."""
        return self._noise

    def with_tx_powers_dbm(self, powers: Mapping[str, float | Tensor]) -> Self:
        """Recompute coverage with selected powers in dBm, sharing the path gains.

        Geometry, antenna weights and noise stay fixed. Scalar tensors retain
        their gradients. A power of -inf mutes a transmitter.
        """
        if not isinstance(powers, Mapping):
            raise TypeError("powers must map transmitter names to dBm values")
        known = set(self.tx_names)
        for name in powers:
            if name not in known:
                raise ValueError(f"Unknown transmitter name {name!r}")
        updated = copy(self)
        watts = list(self.tx_powers.unbind())
        for i, name in enumerate(self.tx_names):
            if name in powers:
                dbm = torch.as_tensor(powers[name], device=self.device)
                if dbm.ndim or dbm.is_complex() or dbm.dtype == torch.bool:
                    raise ValueError(f"Expected a real scalar power for {name!r}")
                watts[i] = dbm_to_watt(dbm.to(self.dtype))
        if watts:
            updated._tx_powers = torch.stack(watts)
            if not torch.isfinite(updated.tx_powers).all():
                raise ValueError("Transmitter powers must produce finite watts")
        return updated

    @property
    def rss(self) -> Tensor:
        """Received signal strength [W], shape `[num_tx, ...]`."""
        pg = self.path_gain
        shape = [pg.shape[0]] + [1] * (pg.ndim - 1)
        return pg * self.tx_powers.reshape(shape)

    @property
    def sinr(self) -> Tensor:
        """Signal-to-interference-plus-noise ratio (linear), shape `[num_tx, ...]`."""
        rss = self.rss
        # Subtracting the serving signal from the total loses weak interferers
        # in float32. Sum the two sides of each row independently.
        zero = torch.zeros_like(rss[:1])
        left = torch.cat((zero, rss[:-1].cumsum(0)))
        right = torch.cat((rss[1:].flip(0).cumsum(0).flip(0), zero))
        return rss / (left + right + self._noise).clamp_min(1e-30)

    @property
    def cell_ind(self) -> Tensor:
        """Serving transmitter by RSS, or -1 for cells without coverage."""
        return self.tx_association("rss")

    def tx_association(self, metric: str = "path_gain") -> Tensor:
        """Best transmitter per cell. Ties favor the first row, no coverage gives -1."""
        best, idx = self._metric(metric).max(dim=0)
        return torch.where(best > 0, idx, -1).to(torch.int32)

    @property
    @abstractmethod
    def cell_centers(self) -> Tensor:
        """3D coordinates of radio map cell centers `[..., 3]` [m]."""

    def cdf(
        self,
        metric: str = "path_gain",
        tx: int | str | None = None,
        bins: int = 200,
    ) -> tuple[Tensor, Tensor]:
        """Empirical CDF `(values, cdf)` of a radio map metric."""
        data = self.transmitter_radio_map(metric, tx).reshape(-1)
        data = data[torch.isfinite(data) & (data > 0.0)]
        if data.numel() == 0:
            z = torch.zeros(bins, dtype=self._dtype, device=self._device)
            return z, z
        vals, _ = torch.sort(data)
        cdf = torch.linspace(0.0, 1.0, vals.numel(), dtype=self._dtype, device=self._device)
        return vals, cdf

    def _metric(self, metric: str) -> Tensor:
        if metric not in ("path_gain", "rss", "sinr"):
            raise ValueError(f"Unknown metric {metric!r}")
        return getattr(self, metric)

    def transmitter_radio_map(self, metric: str = "path_gain", tx: int | str | None = None) -> Tensor:
        """Select one transmitter by name or row, or the best value per cell."""
        if metric == "interference":
            if tx is not None:
                raise ValueError("interference is aggregated relative to the serving transmitter")
            powers = self.rss
            row = powers.argmax(dim=0, keepdim=True)
            return powers.scatter_(0, row, 0.).sum(0)
        values = self._metric(metric)
        if tx is None:
            return values.max(dim=0).values
        if isinstance(tx, str):
            if tx not in self.tx_names:
                raise ValueError(f"Unknown transmitter name {tx!r}")
            tx = self.tx_names.index(tx)
        if type(tx) is not int or not 0 <= tx < self.num_tx:
            raise ValueError(f"Invalid transmitter index {tx!r}")
        return values[tx]

    def sample_positions(
        self,
        num_pos: int,
        metric: str = "path_gain",
        min_val_db: float | None = None,
        max_val_db: float | None = None,
        min_dist: float | None = None,
        max_dist: float | None = None,
        tx_association: bool = True,
        seed: int = 42,
        *,
        return_valid_counts: bool = False,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
        """Sample valid 3D positions per transmitter from the radio map.

        Returns positions `[T, N, 3]` and flat cell indices `[T, N]`, sampled
        with replacement. If a transmitter has no eligible cells, raise unless
        `return_valid_counts=True`. Then append counts `[T]` and fill empty
        rows with NaN positions and -1 indices.
        """
        if type(num_pos) is not int or num_pos <= 0:
            raise ValueError("num_pos must be a positive integer")
        m_all = self._metric(metric)
        num_tx = m_all.shape[0]
        centers_flat = self.cell_centers.reshape(-1, 3)  # [C, 3]
        tx_pos = self.tx_positions  # [T, 3]
        if tx_association:
            cell_assoc = m_all.argmax(dim=0).reshape(-1)
        gen = torch.Generator(device="cpu").manual_seed(seed)

        pos_list = []
        idx_list = []
        for t in range(num_tx):
            vals = m_all[t].reshape(-1)
            mask = vals > 0.0
            if tx_association:
                mask = mask & (cell_assoc == t)
            vals_db = 10.0 * torch.log10(vals.clamp_min(1e-30))
            if min_val_db is not None:
                mask = mask & (vals_db >= float(min_val_db))
            if max_val_db is not None:
                mask = mask & (vals_db <= float(max_val_db))
            dists = torch.linalg.norm(centers_flat - tx_pos[t].unsqueeze(0), dim=-1)
            if min_dist is not None:
                mask = mask & (dists >= float(min_dist))
            if max_dist is not None:
                mask = mask & (dists <= float(max_dist))

            valid_idx = torch.nonzero(mask, as_tuple=False).reshape(-1)
            if valid_idx.numel() == 0:
                if not return_valid_counts:
                    raise ValueError(f"No eligible cells for transmitter {self.tx_names[t]!r}")
                pos_list.append(centers_flat.new_full((num_pos, 3), torch.nan))
                idx_list.append(valid_idx.new_full((num_pos,), -1))
                continue
            chosen_local = torch.randint(0, valid_idx.numel(), (num_pos,), generator=gen).to(self._device)
            chosen = valid_idx[chosen_local]
            pos_list.append(centers_flat[chosen])
            idx_list.append(chosen)

        positions, indices = torch.stack(pos_list), torch.stack(idx_list)
        if return_valid_counts:
            return positions, indices, (indices >= 0).sum(dim=1)
        return positions, indices

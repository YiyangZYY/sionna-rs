"""Base class for ray-traced radio maps.

Follows `RadioMap` in Sionna RT 2.2.1's
`sionna/rt/radio_map_solvers/radio_map.py`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import Tensor


class RadioMap(ABC):
    """Base container for path gain, RSS, SINR, and cell association maps."""

    def __init__(self, scene) -> None:
        self._scene = scene
        self._dtype = scene.dtype
        self._device = scene.device
        self._path_gain: Tensor | None = None

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def path_gain(self) -> Tensor:
        """Linear path gain `[num_tx, ...]`."""
        assert self._path_gain is not None
        return self._path_gain

    @property
    def tx_positions(self) -> Tensor:
        """Transmitter positions `[num_tx, 3]` [m]."""
        return torch.stack(
            [
                tx.position.to(dtype=self._dtype, device=self._device)
                for tx in self._scene.transmitters.values()
            ],
            dim=0,
        )

    @property
    def tx_powers(self) -> Tensor:
        """Transmitter powers `[num_tx]` [W]."""
        return torch.stack(
            [
                tx.power.to(dtype=self._dtype, device=self._device).reshape(())
                for tx in self._scene.transmitters.values()
            ],
            dim=0,
        )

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
        total_rss = rss.sum(dim=0, keepdim=True)
        interference = (total_rss - rss).clamp_min(0.0)
        noise = torch.as_tensor(
            self._scene.thermal_noise_power, dtype=self._dtype, device=self._device
        )
        return rss / (interference + noise).clamp_min(1e-30)

    @property
    def cell_ind(self) -> Tensor:
        """Serving transmitter index `[...]` maximizing RSS (or `-1` if no coverage)."""
        rss = self.rss
        max_rss, idx = rss.max(dim=0)
        return torch.where(max_rss > 0.0, idx.to(torch.int32), torch.full_like(idx, -1, dtype=torch.int32))

    @property
    @abstractmethod
    def cell_centers(self) -> Tensor:
        """3D coordinates of radio map cell centers `[..., 3]` [m]."""

    def cdf(
        self,
        metric: str = "path_gain",
        tx: int | None = None,
        bins: int = 200,
    ) -> tuple[Tensor, Tensor]:
        """Empirical CDF `(values, cdf)` of a radio map metric."""
        data = self._select_metric(metric, tx).reshape(-1)
        data = data[torch.isfinite(data) & (data > 0.0)]
        if data.numel() == 0:
            z = torch.zeros(bins, dtype=self._dtype, device=self._device)
            return z, z
        vals, _ = torch.sort(data)
        cdf = torch.linspace(0.0, 1.0, vals.numel(), dtype=self._dtype, device=self._device)
        return vals, cdf

    def _select_metric(self, metric: str, tx: int | None = None) -> Tensor:
        if metric == "path_gain":
            m = self.path_gain
        elif metric == "rss":
            m = self.rss
        elif metric == "sinr":
            m = self.sinr
        else:
            raise ValueError(f"Unknown metric {metric!r}; expected 'path_gain', 'rss', or 'sinr'")
        if tx is not None:
            return m[tx]
        return m.max(dim=0).values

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
    ) -> tuple[Tensor, Tensor]:
        """Sample valid 3D positions per transmitter from the radio map.

        Returns `(positions [num_tx, num_pos, 3], cell_indices [num_tx, num_pos, ...])`.
        """
        m_all = (
            self.path_gain
            if metric == "path_gain"
            else (self.rss if metric == "rss" else self.sinr)
        )
        num_tx = m_all.shape[0]
        centers_flat = self.cell_centers.reshape(-1, 3)  # [C, 3]
        tx_pos = self.tx_positions  # [T, 3]
        cell_assoc = self.cell_ind.reshape(-1)  # [C]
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
                valid_idx = torch.arange(centers_flat.shape[0], device=self._device)
            chosen_local = torch.randint(0, valid_idx.numel(), (num_pos,), generator=gen).to(self._device)
            chosen = valid_idx[chosen_local]
            pos_list.append(centers_flat[chosen])
            idx_list.append(chosen)

        return torch.stack(pos_list, dim=0), torch.stack(idx_list, dim=0)

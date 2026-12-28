"""Planar 2D grid radio map.

Follows `PlanarRadioMap` in Sionna RT 2.2.1's
`sionna/rt/radio_map_solvers/planar_radio_map.py`.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from sionna_rs.rt.radio_map_solvers.radio_map import RadioMap
from sionna_rs.rt.utils.geometry import rotation_matrix


class PlanarRadioMap(RadioMap):
    """2D planar measurement grid `[num_tx, num_cells_y, num_cells_x]`."""

    def __init__(
        self,
        scene,
        center: Tensor,
        orientation: Tensor,
        size: Tensor,
        cell_size: Tensor,
    ) -> None:
        super().__init__(scene)
        self._center = center.to(dtype=self._dtype, device=self._device).reshape(3)
        self._orientation = orientation.to(dtype=self._dtype, device=self._device).reshape(3)
        self._size = size.to(dtype=self._dtype, device=self._device).reshape(2)
        self._cell_size = cell_size.to(dtype=self._dtype, device=self._device).reshape(2)

        nx = max(1, int(math.ceil(float(self._size[0].item()) / float(self._cell_size[0].item()))))
        ny = max(1, int(math.ceil(float(self._size[1].item()) / float(self._cell_size[1].item()))))
        self._cells_per_dim = (ny, nx)
        self._rot = rotation_matrix(self._orientation)  # [3, 3]

        # Local grid centers: x in [-sx/2, sx/2], y in [-sy/2, sy/2]
        sx = nx * float(self._cell_size[0].item())
        sy = ny * float(self._cell_size[1].item())
        xs = (torch.arange(nx, dtype=self._dtype, device=self._device) + 0.5) * self._cell_size[0] - 0.5 * sx
        ys = (torch.arange(ny, dtype=self._dtype, device=self._device) + 0.5) * self._cell_size[1] - 0.5 * sy
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        local_pts = torch.stack([grid_x, grid_y, torch.zeros_like(grid_x)], dim=-1)  # [ny, nx, 3]
        self._cell_centers = (
            torch.einsum("ij,...j->...i", self._rot, local_pts) + self._center.view(1, 1, 3)
        )
        num_tx = len(scene.transmitters)
        self._path_gain = torch.zeros((num_tx, ny, nx), dtype=self._dtype, device=self._device)

    @property
    def center(self) -> Tensor:
        return self._center

    @property
    def orientation(self) -> Tensor:
        return self._orientation

    @property
    def size(self) -> Tensor:
        return self._size

    @property
    def cell_size(self) -> Tensor:
        return self._cell_size

    @property
    def cells_per_dim(self) -> tuple[int, int]:
        return self._cells_per_dim

    @property
    def cell_centers(self) -> Tensor:
        return self._cell_centers

    @property
    def to_world(self) -> Tensor:
        return self._rot

    def show(
        self,
        metric: str = "path_gain",
        tx: int | str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        show_tx: bool = True,
    ):
        """Plot the 2D radio map in dB (requires matplotlib)."""
        import matplotlib.pyplot as plt
        import numpy as np

        vals = self.transmitter_radio_map(metric, tx).detach().cpu().numpy()
        vals_db = 10.0 * np.log10(np.maximum(vals, 1e-30))
        if metric == "rss":
            vals_db = vals_db + 30.0  # dBm

        fig, ax = plt.subplots()
        im = ax.imshow(vals_db, origin="lower", vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax, label="RSS [dBm]" if metric == "rss" else f"{metric} [dB]")
        ax.set_xlabel("Cell X")
        ax.set_ylabel("Cell Y")
        ax.set_title(f"Radio Map ({metric})")
        if show_tx and self.num_tx > 0:
            local = (self.tx_positions - self.center) @ self.to_world
            ny, nx = self.cells_per_dim
            xy = local[:, :2] / self.cell_size + local.new_tensor([(nx - 1) / 2, (ny - 1) / 2])
            xy = xy.detach().cpu().numpy()
            ax.scatter(*xy.T, c="red", marker="+", s=60, label="TX")
            for name, point in zip(self.tx_names, xy, strict=True):
                ax.annotate(name, point, xytext=(4, 4), textcoords="offset points")
        return fig

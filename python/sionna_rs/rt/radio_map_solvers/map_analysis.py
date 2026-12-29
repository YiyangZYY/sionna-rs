"""Inspect full and streaming maps in Sionna RT 2.2.1 radio_map.py units.

A budget describes the sampled cell. It cannot identify propagation paths
or recover individual interferers discarded by the streaming solver.
"""

import math

import numpy as np
import torch


def _db(value, offset=0.):
    return 10 * math.log10(value) + offset if value > 0 else -math.inf


def plane_vectors(grid):
    """Return the two world-space steps of a planar map, including one-cell axes."""
    if grid.cell_centers.ndim != 3:
        return None
    if hasattr(grid, "cell_vectors"):
        return grid.cell_vectors
    return grid.to_world[:, :2].T * grid.cell_size[:, None]


def _cell(grid, position):
    vectors = plane_vectors(grid)
    if vectors is None:
        raise ValueError("explain requires a planar map")
    # Preserve Python float precision for double grids at large world offsets.
    if not torch.is_tensor(position):
        position = np.asarray(position)
    point = torch.as_tensor(position, device=vectors.device)
    if point.shape != (3,) or point.is_complex() or not torch.isfinite(point).all():
        raise ValueError("position must be a finite [x, y, z] in metres")
    point = point.to(vectors)
    origin = grid.cell_centers[0, 0]
    delta = point - origin
    # Orthogonal steps encode both rotation and cell size.
    coords = (vectors @ delta) / vectors.square().sum(1)
    residual = delta - coords @ vectors
    scale = point.abs().max() + origin.abs().max()
    tolerance = (16 * torch.finfo(point.dtype).eps * scale).clamp_min(1e-5)
    x, y = (coords + .5).floor().long().tolist()
    ny, nx = grid.cell_centers.shape[:2]
    if not (0 <= x < nx and 0 <= y < ny and residual.norm() <= tolerance):
        raise ValueError("position lies outside the measurement plane or grid")
    return y, x


class MapAnalysis:
    """Read-only plots and per-cell diagnostics shared by both map types."""

    def plot(self, metric="rss", *, ax=None, tx=None, cmap="viridis",
             vmin=None, vmax=None, colorbar=True):
        """Draw a map in world metres on a new or existing Matplotlib Axes."""
        from sionna_rs.rt.visualization.preview import draw_scene

        return draw_scene(None, ax, projection=None, radio_map=self, paths=None,
                          metric=metric, tx=tx, cmap=cmap, vmin=vmin, vmax=vmax,
                          colorbar=colorbar, show_devices=False, show_labels=False,
                          show_geometry=False)

    def plot_diff(self, before, metric="sinr", *, ax=None, tx=None, cmap="RdBu_r",
                  vmin=None, vmax=None, colorbar=True):
        """Draw this map minus an aligned earlier map in dB, masking undefined ratios."""
        from sionna_rs.rt.visualization.map_plots import plot_diff

        return plot_diff(self, before, metric, ax, tx, cmap, vmin, vmax, colorbar)

    def plot_cdf(self, metric="sinr", *, ax=None, tx=None, **style):
        """Plot an empirical CDF over finite positive cells. Style is passed to Axes.step."""
        from sionna_rs.rt.visualization.map_plots import plot_cdf

        return plot_cdf(self, metric, ax, tx, style)

    def plot_outage(self, threshold, metric="sinr", *, ax=None, tx=None, colorbar=True):
        """Mark cells below threshold (dB for SINR, dBm for RSS), including outages."""
        from sionna_rs.rt.visualization.map_plots import plot_outage

        return plot_outage(self, threshold, metric, ax, tx, colorbar)

    @torch.no_grad()
    def explain(self, position, *, top_k=3):
        """Return the link budget at the cell containing a world-space point [m].

        Zero power is -inf dBm. Missing details are None. Full maps list up
        to top_k positive interferers with ties resolved in scene order.
        """
        if type(top_k) is not int or top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        cell = _cell(self, position)
        noise = self.thermal_noise_power
        tx_power = gain = interferers = None
        if hasattr(self, "tx_powers"):
            # Slice before multiplication to avoid a full RSS stack.
            gains = self.path_gain[:, cell[0], cell[1]]
            powers = gains * self.tx_powers
            strongest, row = powers.max(0)
            best = float(strongest)
            index = int(row) if best > 0 else -1
            if index >= 0:
                tx_power = _db(float(self.tx_powers[index]), 30)
                gain = _db(float(gains[index]))
                powers[index] = 0.
            interference = float(powers.sum())
            sinr = best / max(interference + noise, 1e-30)
            rows = powers.argsort(descending=True, stable=True)[:top_k]
            interferers = [
                {"tx": self.tx_names[i], "rss_dbm": _db(watts, 30)}
                for i, watts in zip(rows.tolist(), powers[rows].tolist(), strict=True) if watts > 0
            ]
        else:
            index = int(self.cell_ind[cell])
            best = float(self.rss[cell])
            interference = float(self.interference[cell])
            sinr = float(self.sinr[cell])
        return {
            "cell": cell, "center_m": self.cell_centers[cell].tolist(),
            "serving_tx": self.tx_names[index] if index >= 0 else None,
            "tx_power_dbm": tx_power, "path_gain_db": gain,
            "rss_dbm": _db(best, 30), "interference_dbm": _db(interference, 30),
            "noise_dbm": _db(noise, 30) if noise is not None else None,
            "sinr_db": _db(sinr), "interferers": interferers,
        }

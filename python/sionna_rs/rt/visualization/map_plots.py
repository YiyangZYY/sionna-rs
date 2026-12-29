"""Map comparisons in the dB and dBm conventions of Sionna RT 2.2.1's radio_map.py."""

import numpy as np
import torch

from sionna_rs.rt.radio_map_solvers.map_analysis import plane_vectors

from .coverage import LABELS, select_coverage
from .preview import _map_layer


def _axes(ax):
    if ax is None:
        import matplotlib.pyplot as plt
        _, ax = plt.subplots()
    if ax.name != "rectilinear":
        raise ValueError("provide a 2D Cartesian Axes")
    return ax


def _aligned(after, before):
    # Centers alone do not distinguish different one-cell planes.
    for a, b in ((after.cell_centers, before.cell_centers), (plane_vectors(after), plane_vectors(before))):
        if a is None and b is None:
            continue
        if (a is None or b is None or a.shape != b.shape
                or not torch.allclose(a, b.to(a), rtol=0., atol=1e-5)):
            raise ValueError("map comparisons require aligned cell centers and grid vectors")


def _layer(grid, ax, values, cmap, norm, label, colorbar, ticks=None):
    ax = _axes(ax)
    artist = _map_layer(ax, grid, values, 2, cmap=cmap, norm=norm)
    if colorbar:
        bar = ax.figure.colorbar(artist, ax=ax, label=label)
        if ticks:
            bar.set_ticks([0., 1.], labels=ticks)
    ax.set_aspect("equal", adjustable="box")
    if not ax.get_xlabel():
        ax.set_xlabel("X [m]")
    if not ax.get_ylabel():
        ax.set_ylabel("Y [m]")
    return ax


@torch.no_grad()
def plot_diff(after, before, metric, ax, tx, cmap, vmin, vmax, colorbar):
    from matplotlib.colors import TwoSlopeNorm

    _aligned(after, before)
    if metric not in LABELS:
        raise ValueError(f"Unknown numeric metric {metric!r}")
    if isinstance(tx, int) and after.tx_names != before.tx_names:
        raise ValueError("select a transmitter by name when comparing different TX orders")
    current = select_coverage(after, metric, tx, None)
    original = select_coverage(before, metric, tx, None)
    a = np.ma.masked_all(current.mask.size)
    b = np.ma.masked_all(original.mask.size)
    a[current.mask], b[original.mask] = current.values, original.values
    delta = a - b
    span = np.abs(delta.compressed()).max(initial=0.) or 1.
    lo = -span if vmin is None else float(vmin)
    hi = span if vmax is None else float(vmax)
    if not np.isfinite([lo, hi]).all() or not lo < 0 < hi:
        raise ValueError("difference limits must be finite and straddle zero")
    return _layer(after, ax, delta, cmap, TwoSlopeNorm(0., lo, hi),
                  f"Δ {LABELS[metric]} [dB]", colorbar)


@torch.no_grad()
def plot_outage(grid, threshold, metric, ax, tx, colorbar):
    from matplotlib.colors import BoundaryNorm, ListedColormap

    if metric not in ("rss", "sinr") or not np.isfinite(float(threshold)):
        raise ValueError("outage requires rss or sinr and a finite threshold")
    data = select_coverage(grid, metric, tx, None)
    outage = np.ones(data.mask.size, dtype=np.int8)
    outage[data.mask] = data.values < float(threshold)
    label = f"{LABELS[metric]} < {float(threshold):g} {data.unit}"
    return _layer(grid, ax, outage, ListedColormap(["#d6eae7", "#b83c29"]),
                  BoundaryNorm([-.5, .5, 1.5], 2), label, colorbar, ("Covered", "Outage"))


@torch.no_grad()
def plot_cdf(grid, metric, ax, tx, style):
    if metric not in LABELS:
        raise ValueError(f"Unknown numeric metric {metric!r}")
    data = select_coverage(grid, metric, tx, None)
    if not data.values.size:
        raise ValueError("no finite positive samples for this CDF")
    values = np.sort(data.values)
    ax = _axes(ax)
    ax.step(np.r_[values[0], values], np.arange(values.size + 1) / values.size,
            where="post", **style)
    if not ax.get_xlabel():
        ax.set_xlabel(f"{LABELS[metric]} [{data.unit}]")
    if not ax.get_ylabel():
        ax.set_ylabel("Empirical CDF")
    return ax

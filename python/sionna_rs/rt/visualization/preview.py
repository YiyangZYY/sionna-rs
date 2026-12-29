"""Matplotlib alternative to Sionna RT 2.2.1's sionna/rt/preview.py.

Project the scene onto world XY for a plan view, or draw on an Axes3D.
The plotting extra is loaded only when a plot is requested.
"""

import numpy as np
import torch

from sionna_rs.rt import MeshRadioMap
from sionna_rs.rt.radio_map_solvers.map_analysis import plane_vectors
from .coverage import LABELS, select_coverage
from .geometry import check_scene, path_strips, tx_colors


def _positions(devices):
    if not devices:
        return np.empty((0, 3))
    return np.stack([d.position.cpu().numpy() for d in devices.values()])


def _triangles(obj):
    return obj.world_vertices().cpu().numpy()[obj.faces.long().cpu().numpy()]


def _corners(grid, centers):
    """Use the actual cell basis even for a rotated or one-cell plane."""
    ny, nx = centers.shape[:2]
    vectors = plane_vectors(grid)
    if vectors is None:
        return None
    dx, dy = vectors.cpu().numpy()
    return (centers[0, 0] + (np.arange(nx + 1)[None, :, None] - .5) * dx
            + (np.arange(ny + 1)[:, None, None] - .5) * dy)


def _map_layer(ax, grid, values, dim, **style):
    from matplotlib.collections import PolyCollection

    centers = grid.cell_centers.cpu().numpy()
    if dim == 2 and isinstance(grid, MeshRadioMap):
        layer = PolyCollection(_triangles(grid.measurement_surface)[:, :, :2],
                               array=values, edgecolors="none", **style)
        ax.add_collection(layer)
        ax.autoscale_view()
        return layer
    if dim == 2 and centers.ndim == 3:
        edges = _corners(grid, centers)
        if edges is not None:
            return ax.pcolormesh(edges[..., 0], edges[..., 1], values.reshape(centers.shape[:2]),
                                 shading="flat", rasterized=True, **style)
    # Streaming mesh maps retain cell centers but no mesh topology.
    points = centers.reshape(-1, 3)[:, :dim]
    return ax.scatter(*points.T, c=values, s=9, marker="s", linewidths=0, **style)


@torch.no_grad()
def draw_scene(scene, ax, *, projection, radio_map, paths, metric, tx, cmap, vmin, vmax,
               colorbar, show_devices, show_labels, show_geometry):
    try:
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection, PolyCollection
        from matplotlib.colors import ListedColormap, Normalize
    except ModuleNotFoundError as exc:
        raise ImportError("Scene.preview and map plots require the plot extra (matplotlib)") from exc

    if scene is not None:
        check_scene(scene, radio_map, paths)
    if projection not in (None, "2d", "3d"):
        raise ValueError("projection must be '2d' or '3d'")
    if ax is not None:
        actual = {"rectilinear": "2d", "3d": "3d"}.get(ax.name)
        if actual is None or projection not in (None, actual):
            raise ValueError("projection must match a Cartesian 2D or 3D Axes")
        projection = actual
    dim = 3 if projection == "3d" else 2
    if dim == 3:
        from mpl_toolkits.mplot3d.art3d import Line3DCollection as LineCollection
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection as PolyCollection

    count = len(scene.transmitters) if scene is not None else len(radio_map.tx_names)
    colors = tx_colors(count) / 255. if show_devices or paths is not None or metric == "association" else None
    if radio_map is None:
        if tx is not None or vmin is not None or vmax is not None or metric != "rss":
            raise ValueError("map options require a radio_map")
    elif metric == "association":
        if tx is not None or vmin is not None or vmax is not None:
            raise ValueError("association has no per-TX selection or numeric limits")
        values = np.ma.masked_less(radio_map.cell_ind.cpu().numpy().reshape(-1), 0)
        cmap = ListedColormap(colors)
        norm = Normalize(-.5, len(colors) - .5)
    else:
        if metric not in LABELS:
            raise ValueError(f"Unknown metric {metric!r}")
        data = select_coverage(radio_map, metric, tx, None)
        values = np.ma.masked_all(len(data.mask))
        values[data.mask] = data.values
        lo, hi = data.limits or (0., 1.)
        if vmin is not None:
            lo = float(vmin)
            if vmax is None:
                hi = max(hi, lo + .5)
        if vmax is not None:
            hi = float(vmax)
            if vmin is None:
                lo = min(lo, hi - .5)
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError("vmin and vmax must be finite and increasing")
        norm = Normalize(lo, hi)

    create_axes = ax is None
    if create_axes:
        _, ax = plt.subplots(subplot_kw={"projection": "3d"} if dim == 3 else {})
    if show_geometry:
        for obj in scene.objects.values():
            if not obj.num_faces:
                continue
            triangles = _triangles(obj)
            mesh = PolyCollection(
                triangles[:, :, :dim], facecolors="#cbd5df", edgecolors="#8393a5" if dim == 3 else "none",
                linewidths=.25, alpha=.17 if dim == 3 else .65, zorder=0,
            )
            if dim == 3:
                had_data = ax.has_data()
                ax.add_collection3d(mesh)
                ax.auto_scale_xyz(*triangles.reshape(-1, 3).T, had_data=had_data)
            else:
                ax.add_collection(mesh)
                ax.autoscale_view()
    if radio_map is not None:
        layer = _map_layer(ax, radio_map, values, dim, cmap=cmap, norm=norm)
        if colorbar:
            spacing = {"pad": .16, "shrink": .72} if dim == 3 else {}
            if metric == "association":
                bar = ax.figure.colorbar(layer, ax=ax, label="Serving TX", **spacing)
                if len(colors) <= 20:
                    bar.set_ticks(range(len(colors)), labels=radio_map.tx_names)
            else:
                label = LABELS[metric]
                ax.figure.colorbar(layer, ax=ax, label=f"{label} [{data.unit}]", **spacing)

    if paths is not None or show_devices:
        tx_xyz, rx_xyz = _positions(scene.transmitters), _positions(scene.receivers)
    if paths is not None:
        for row, strips in path_strips(paths, tx_xyz, rx_xyz):
            segments = [line[:, :dim] for line in strips]
            lines = LineCollection(segments, colors=[colors[row]], linewidths=1.4, zorder=3)
            if dim == 3:
                had_data = ax.has_data()
                ax.add_collection3d(lines)
                ax.auto_scale_xyz(*np.concatenate(segments).T, had_data=had_data)
            else:
                ax.add_collection(lines)
                ax.autoscale_view()
    if show_devices:
        for devices, xyz, marker, color, label in (
            (scene.transmitters, tx_xyz, "^", colors, "TX"),
            (scene.receivers, rx_xyz, "o", "#ffffff", "RX"),
        ):
            if devices:
                ax.scatter(*xyz[:, :dim].T, marker=marker, color=color, s=52,
                           edgecolors="#132a40", label=label, zorder=4)
                if show_labels:
                    for name, point in zip(devices, xyz, strict=True):
                        if dim == 3:
                            ax.text(*point, name)
                        else:
                            ax.annotate(name, point[:2], xytext=(5, 5), textcoords="offset points",
                                        bbox=dict(fc="white", ec="none", alpha=.85, pad=1.5), zorder=5)
    if dim == 2:
        ax.set_aspect("equal", adjustable="box")
    elif create_axes:
        spans = [np.ptp(limits) for limits in (ax.get_xlim(), ax.get_ylim(), ax.get_zlim())]
        ax.set_box_aspect(spans)
    for axis in "xyz"[:dim]:
        if not getattr(ax, f"get_{axis}label")():
            getattr(ax, f"set_{axis}label")(f"{axis.upper()} [m]")
    return ax

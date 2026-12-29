"""Color RT map samples using the same dB and dBm units as PlanarRadioMap.show."""

from dataclasses import dataclass

import numpy as np

from sionna_rs.rt import RadioMap


LABELS = {"path_gain": "Path gain", "rss": "RSS", "sinr": "SINR", "interference": "Interference"}


@dataclass(frozen=True)
class Coverage:
    metric: str
    transmitter: str | None
    mask: np.ndarray
    values: np.ndarray
    limits: tuple[float, float] | None

    @property
    def unit(self) -> str:
        return "dBm" if self.metric in ("rss", "interference") else "dB"


def select_coverage(
    radio_map: RadioMap | None,
    metric: str | None,
    tx: int | str | None,
    value_range: tuple[float, float] | None,
) -> Coverage | None:
    """Return the requested numeric map, or None for categorical association."""
    if metric is None and tx is None and value_range is None:
        return None
    if radio_map is None:
        raise ValueError("metric, tx and value_range require a radio_map")
    if value_range is not None:
        limits = np.asarray(value_range, dtype=float)
        if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
            raise ValueError("value_range must be two finite, increasing limits")
        value_range = float(limits[0]), float(limits[1])

    metric = "rss" if metric is None else metric
    samples = radio_map.transmitter_radio_map(metric, tx).detach().cpu().numpy().reshape(-1)
    transmitter = radio_map.tx_names[tx] if isinstance(tx, int) else tx
    mask = np.isfinite(samples) & (samples > 0)
    values = 10 * np.log10(samples[mask].astype(np.float64))
    if metric in ("rss", "interference"):
        values += 30  # watts to dBm
    if value_range is None and values.size:
        lo, hi = float(values.min()), float(values.max())
        value_range = (lo, hi) if lo < hi else (lo - 0.5, hi + 0.5)
    return Coverage(metric, transmitter, mask, values, value_range)


def color_scale(coverage: Coverage) -> tuple[np.ndarray, np.ndarray]:
    """Use one normalization for the scene colors and the standalone legend image."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        from matplotlib.figure import Figure
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        raise ImportError("numeric coverage requires the plot extra (matplotlib)") from exc

    scale = ScalarMappable(norm=Normalize(*coverage.limits, clip=True), cmap="viridis")
    rgb = scale.to_rgba(coverage.values, bytes=True)[:, :3]
    fig = Figure(figsize=(5.4, 1.0), dpi=150)
    canvas = FigureCanvasAgg(fig)
    axis = fig.add_axes([0.10, 0.54, 0.80, 0.21])
    label = LABELS[coverage.metric]
    fig.colorbar(scale, cax=axis, orientation="horizontal", label=f"{label} [{coverage.unit}]")
    canvas.draw()
    return rgb, np.asarray(canvas.buffer_rgba())[:, :, :3].copy()

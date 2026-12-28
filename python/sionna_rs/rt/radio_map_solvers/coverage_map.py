"""Serving-site metrics computed without storing Sionna RT's full per-TX map."""

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class CoverageMap:
    """Inference result with one value per cell and no per-transmitter layers.

    `cell_ind` indexes `tx_names`, or -1 without coverage. The serving site
    maximizes RSS. RSS and aggregate interference are in watts, SINR is linear.
    All transmitters share the same channel and thermal noise power.
    """

    tx_names: tuple[str, ...]
    tx_positions: Tensor
    cell_centers: Tensor
    cell_ind: Tensor
    rss: Tensor
    interference: Tensor
    sinr: Tensor
    cell_vectors: Tensor | None = None  # World-frame steps [2, 3] on a planar map.

    def transmitter_radio_map(self, metric: str = "rss", tx: int | str | None = None) -> Tensor:
        """Return the best RSS or SINR, including for numeric Rerun export."""
        if tx is not None or metric not in ("rss", "sinr"):
            raise ValueError("Per-site values and path gain require output='full'")
        return self.rss if metric == "rss" else self.sinr

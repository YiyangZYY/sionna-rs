"""Exact co-channel power sweeps using Sionna RT 2.2.1 radio map definitions.

A sweep owns a snapshot. Store gains for adjustable rows and a single
coverage reduction for everything else. No subtraction from a rounded total.
"""

from collections.abc import Mapping
from copy import copy

import torch

from ..radio_map_solvers.budget import _bytes, estimate_coverage
from ..radio_map_solvers.coverage import CoverageAccumulator
from ..radio_map_solvers.coverage_map import CoverageMap
from ..radio_map_solvers.radio_map_solver import RadioMapSolver
from .edit_cache import EditCache
from .retrace import RetraceSnapshot
from .sites import expand_sites, sector_azimuths


def _subset(scene, names, rows, beam):
    """Share geometry, preserving the global order within each group."""
    part = copy(scene)
    part._transmitters = {names[i]: scene.get(names[i]) for i in rows}
    if isinstance(beam, Mapping):
        return part, {names[i]: beam[names[i]] for i in rows}
    if isinstance(beam, torch.Tensor) and beam.ndim == 2:
        return part, beam[rows]
    return part, beam


class PowerSweep:
    """Frozen deployment experiment, one solve per proposed change.

    Every solve starts from the prepared configuration. Rebuild the sweep
    to change the scene geometry, antenna arrays, grid or fixed sites.
    """

    @torch.no_grad()
    def __init__(self, scene, sites, editable, *, precoding_vec=None, memory_budget=None,
                 edit_cache_bytes=None, **options):
        self._sites = {name: site.names for name, site in sites.items()}
        self._names = tuple(scene.transmitters)
        active = set(expand_sites(self._sites, editable))
        self._editable = active
        if not active or not active.issubset(self._names):
            raise ValueError("editable must select known sites or sectors")
        if "output" in options or "distributed" in options or "measurement_surface" in options:
            raise ValueError("Power sweeps require a single planar grid")
        options.setdefault("max_depth", 0)
        if edit_cache_bytes is None:
            edit_cache_bytes = 64 * 1024**2
        if type(edit_cache_bytes) is not int or edit_cache_bytes < 0:
            raise ValueError("edit_cache_bytes must be a nonnegative integer")
        if memory_budget is not None:
            if options["max_depth"] != 0:
                raise ValueError("memory_budget supports direct coverage only")
            plan = estimate_coverage(scene, size=options.get("size"), cell_size=options.get("cell_size", (10., 10.)),
                                     memory_budget=memory_budget, cached_tx=len(active),
                                     tx_batch_size=options.get("tx_batch_size"),
                                     cell_batch_size=options.get("cell_batch_size"))
            options.update(tx_batch_size=plan.tx_batch_size, cell_batch_size=plan.cell_batch_size)
            edit_cache_bytes = min(edit_cache_bytes, _bytes(memory_budget) - plan.estimated_bytes)
        options.setdefault("tx_batch_size", 16)
        options.setdefault("cell_batch_size", 4096)
        # Validate the complete beam specification before slicing by TX.
        if isinstance(precoding_vec, Mapping):
            if set(precoding_vec) != set(self._names):
                raise ValueError("precoding_vec must provide one beam per transmitter")
        elif precoding_vec is not None and not isinstance(precoding_vec, str):
            from ..radio_map_solvers.precoding import precoding_weights

            arrays = [tx.array if tx.array is not None else scene.tx_array for tx in scene.transmitters.values()]
            if any(a is None for a in arrays):
                raise ValueError("Every transmitter needs an array")
            precoding_vec = precoding_weights(scene, precoding_vec, arrays)

        _ = scene.bvh  # Build once before sharing with the two registry views.
        solver = RadioMapSolver()
        rows = [i for i, name in enumerate(self._names) if name in active]
        fixed = [i for i, name in enumerate(self._names) if name not in active]
        self._rows = torch.tensor(rows, device=scene.device)
        self._positions = torch.stack([tx.position.to(device=scene.device, dtype=scene.dtype)
                                       for tx in scene.transmitters.values()])
        self._background = None
        if fixed:
            part, beam = _subset(scene, self._names, fixed, precoding_vec)
            result = solver(part, precoding_vec=beam, output="coverage", **options)
            # Convert local winners to scene rows, preserving the outage sentinel.
            lookup = torch.tensor(fixed + [-1], device=scene.device)
            self._background = (lookup[result.cell_ind.long()].flatten(),
                                result.rss.flatten(), result.interference.flatten())
        part, beam = _subset(scene, self._names, rows, precoding_vec)
        self._grid = solver(part, precoding_vec=beam, output="full", **options)
        self._cache = EditCache(self._grid, edit_cache_bytes)
        self._snapshot = None
        if options["max_depth"] > 0 or options.get("los", True):
            self._snapshot = RetraceSnapshot(part, beam, self._grid, options)
        self._batch = options["tx_batch_size"] or 16
        self._tile = options["cell_batch_size"] or 4096
        self._vectors = self._grid.to_world[:, :2].T * self._grid.cell_size[:, None]

    @property
    def editable(self) -> tuple[str, ...]:
        return self._grid.tx_names

    @property
    def gain_bytes(self) -> int:
        """Storage for the adjustable gain layers alone."""
        gain = self._grid.path_gain
        return gain.numel() * gain.element_size()

    @property
    def edit_cache_bytes(self) -> int:
        """Bytes occupied by cached gain layers for edits, excluding the baseline."""
        return self._cache.nbytes

    def clear_edit_cache(self) -> None:
        """Release cached edits while retaining the original prepared snapshot."""
        self._cache.clear()

    def _expand(self, values, field):
        if values is None:
            return {}
        if not isinstance(values, Mapping):
            raise TypeError(f"{field} must map site or sector names to values")
        changes = {}
        for name, value in values.items():
            for label in expand_sites(self._sites, [name]):
                if label not in self._editable or label in changes:
                    raise ValueError(f"Unknown, fixed or repeated sector {label!r}")
                changes[label] = value
        return changes

    @torch.no_grad()
    def solve(self, powers_dbm: Mapping[str, float] | None = None, *,
              positions=None, azimuth_deg=None, downtilt_deg=None, beams=None) -> CoverageMap:
        """Evaluate changes from the original snapshot, keyed by site or sector.

        A power of -inf dBm mutes a transmitter. Override
        XYZ positions in metres, absolute sector angles in degrees or
        per-port beam vectors. A site-level azimuth sets its first sector
        and keeps equal sector spacing.
        """
        grid = self._grid.with_tx_powers_dbm(self._expand(powers_dbm, "powers_dbm"))
        moved = self._expand(positions, "positions")
        yaw = self._expand(azimuth_deg, "azimuth_deg")
        tilt = self._expand(downtilt_deg, "downtilt_deg")
        weights = self._expand(beams, "beams")
        gain = grid.path_gain.flatten(1)
        summary = CoverageAccumulator(gain.shape[1], dtype=gain.dtype, device=gain.device)
        if self._background is not None:
            summary.seed(*self._background)
        locations = self._positions.clone()
        changed = []
        if moved or yaw or tilt or weights:
            if self._snapshot is None:
                raise ValueError("Retracing requires los=True or max_depth > 0")
            for name in (azimuth_deg or {}):
                sectors = self._sites.get(name, ())
                if len(sectors) > 1:
                    angles = sector_azimuths(self._snapshot.scene, azimuth_deg[name], len(sectors))
                    yaw.update(zip(sectors, angles, strict=True))
            changed = self._snapshot.accumulate(
                summary, grid, self._rows, locations, self._batch, self._tile,
                moved=moved, yaw=yaw, tilt=tilt, beams=weights, cache=self._cache,
            )

        # Read only contiguous runs of unchanged layers. Never duplicate a
        # [TX, cells] gain stack just to replace a few rows.
        start = 0
        for stop in [*changed, len(gain)]:
            for row in range(start, stop, self._batch):
                rows = slice(row, min(row + self._batch, stop))
                for offset in range(0, gain.shape[1], self._tile):
                    tile = slice(offset, offset + self._tile)
                    powers = gain[rows, tile] * grid.tx_powers[rows, None]
                    summary.add_ordered_tile(powers, self._rows[rows], tile)
            start = stop + 1
        values = summary.finish(grid.thermal_noise_power)
        shape = grid.cell_centers.shape[:-1]
        return CoverageMap(self._names, locations, grid.cell_centers.clone(),
                           *(v.reshape(shape) for v in values),
                           cell_vectors=self._vectors.clone(),
                           thermal_noise_power=grid.thermal_noise_power)

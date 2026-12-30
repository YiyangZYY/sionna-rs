"""Site and sector workflows over Sionna RT 2.2.1's scene and radio map APIs."""

import csv
from types import MappingProxyType

from ..constants import DEFAULT_TRANSMIT_POWER_DBM
from ..radio_map_solvers import RadioMapSolver
from ..scene import Scene, load_scene
from .adaptive import AdaptiveCoverage, adaptive_coverage
from .power_sweep import PowerSweep
from .sites import Site, deploy


class Network:
    """Manage co-channel sites on one Scene. Existing TXs start as individual sites."""

    def __init__(self, scene: Scene | None = None, **scene_options):
        if scene is None:
            scene = Scene(**scene_options)
        elif not isinstance(scene, Scene) or scene_options:
            raise TypeError("Supply an existing Scene or keyword arguments for a new Scene")
        self.scene = scene
        self._sites = {name: Site(scene, (name,)) for name in scene.transmitters}

    @classmethod
    def from_scene(cls, source, **options):
        """Wrap an existing Scene or load a Mitsuba XML file once."""
        if isinstance(source, Scene):
            return cls(source, **options)
        return cls(load_scene(source, **options))

    @property
    def sites(self):
        return MappingProxyType(self._sites)

    @property
    def sectors(self):
        """Sector names and transmitters in the order used by coverage and mobility."""
        return self.scene.transmitters

    def add_sites(self, positions, *, names=None, sectors=1, power_dbm=DEFAULT_TRANSMIT_POWER_DBM,
                  azimuth_deg=0., downtilt_deg=0., arrays=None):
        """Add [sites, 3] metres with equally spaced sectors and per-sector power."""
        if names is None:
            names = [f"site{i + len(self._sites)}" for i in range(len(positions))]
        elif isinstance(names, str):
            names = [names]
        added = deploy(self.scene, positions, names, sectors, power_dbm, azimuth_deg,
                       downtilt_deg, arrays, self._sites)
        self._sites.update(added)
        return added

    def load_sites(self, filename, *, sectors=1, arrays=None):
        """Read name,x,y,z,power_dbm and optional azimuth_deg,downtilt_deg from CSV."""
        with open(filename, newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        if not rows or not {"name", "x", "y", "z", "power_dbm"}.issubset(rows[0]):
            raise ValueError("Expected CSV rows with name,x,y,z,power_dbm")
        return self.add_sites(
            [[float(r[k]) for k in ("x", "y", "z")] for r in rows],
            names=[r["name"] for r in rows], sectors=sectors, arrays=arrays,
            power_dbm=[float(r["power_dbm"]) for r in rows],
            azimuth_deg=[float(r.get("azimuth_deg") or 0) for r in rows],
            downtilt_deg=[float(r.get("downtilt_deg") or 0) for r in rows],
        )

    def estimate(self, **options):
        """Estimate the working memory of direct planar coverage."""
        return RadioMapSolver().estimate(self.scene, **options)

    def coverage(self, *, max_depth=0, **options):
        """Trace a coverage summary. Defaults to direct paths only."""
        return RadioMapSolver()(self.scene, output="coverage", max_depth=max_depth, **options)

    def adaptive_coverage(self, *, initial_samples=1024, max_samples=65536, rtol=.05,
                          **options) -> AdaptiveCoverage:
        """Double each TX's sampled rays until its relative L1 gain change is at most rtol.

        The default is one Jones reflection. Direct and diffracted power are
        evaluated separately. Report final and cumulative launches per sector.
        A small change is a stopping heuristic, not an error bound.
        """
        return adaptive_coverage(self.scene, initial_samples=initial_samples,
                                 max_samples=max_samples, rtol=rtol, **options)

    def prepare(self, editable, *, edit_cache_bytes=None, **options) -> PowerSweep:
        """Cache selected gain layers and the remaining sites' coverage summary.

        Repeated pose and beam edits reuse up to 512 recently traced sector
        layers. The default storage limit is 64 MiB, reduced to the remaining
        memory_budget when supplied. Set edit_cache_bytes=0 to disable reuse.
        """
        return PowerSweep(self.scene, self._sites, editable, edit_cache_bytes=edit_cache_bytes, **options)

    def simulate(self, positions, **options):
        """Simulate direct links, handovers and load along [steps, users, 3] tracks."""
        from .mobility import simulate_tracks

        return simulate_tracks(self.scene, positions, **options)

    def iter_simulate(self, positions, *, chunk_size=128, **options):
        """Yield consecutive MobilityResult blocks of at most chunk_size steps.

        Supply [steps, users, 3] tracks in metres and the same options as
        simulate. Handover decisions continue across block boundaries.
        Keep the scene and input tensors unchanged during iteration.
        """
        from .mobility import iter_simulate_tracks

        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        return iter_simulate_tracks(self.scene, positions, chunk_size=chunk_size, **options)

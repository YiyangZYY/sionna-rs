"""Prepared planar coverage profiles and per-group service times for EnginePool."""

from collections.abc import Mapping
from dataclasses import dataclass

from ..scene import Scene
from .coverage_worker import CoverageWorker


@dataclass
class DispatchHistory:
    """Successful dispatches. Times are exponentially smoothed ms per frame."""

    capacity: int
    completed: int = 0
    batches: int = 0
    single_ms: float | None = None
    batch_ms: float | None = None
    since_batch: int = 0
    since_single: int = 0
    steps: int = 0
    frame_steps: int = 0
    peak_active: int = 0
    limited_steps: int = 0
    oom_retries: int = 0
    step_ms: float | None = None
    slot_bytes: int | None = None
    last_limit: int | None = None

    def observe_step(self, active, finished, elapsed_ms, limit, retries):
        self.steps += 1
        self.frame_steps += active
        self.peak_active = max(active, self.peak_active)
        self.last_limit = limit
        self.limited_steps += int(limit < self.capacity)
        self.oom_retries += retries
        self.completed += finished
        self.batches += int(finished > 0)
        cost = elapsed_ms / active
        self.step_ms = cost if self.step_ms is None else .75 * self.step_ms + .25 * cost

    def observe(self, count, elapsed_ms):
        self.completed += count
        self.batches += 1
        if count == 1:
            self.single_ms = elapsed_ms if self.single_ms is None else .75 * self.single_ms + .25 * elapsed_ms
            self.since_single = 0
            self.since_batch += 1
        elif count == self.capacity:
            cost = elapsed_ms / count
            self.batch_ms = cost if self.batch_ms is None else .75 * self.batch_ms + .25 * cost
            self.since_batch = 0
            self.since_single += 1

    def next_size(self):
        # Probe both modes even under sustained load. A slow batch may be
        # temporary when a different process is sharing the same GPU.
        if self.single_ms is None or self.since_single >= 16:
            return 1
        if self.batch_ms is not None and self.batch_ms > 1.05 * self.single_ms and self.since_batch < 8:
            return 1
        return self.capacity


class CoverageProfile:
    def __init__(self, scene, groups, cache, max_batch_size, **options):
        if not isinstance(scene, Scene):
            raise TypeError("Expected a Scene")
        if groups[0][0].type == "cpu" and scene.device.type != "cpu":
            raise ValueError("CPU groups require a CPU scene")
        if type(max_batch_size) is not int or max_batch_size < 1:
            raise ValueError("max_batch_size must be a positive integer")
        self.workers = [CoverageWorker(scene, group, max_batch_size, _geometry_cache=cache, **options)
                        for group in groups]
        self.history = [DispatchHistory(w.batch_size, slot_bytes=w.continuous.slot_bytes if w.continuous else None)
                        for w in self.workers]
        engine = self.workers[0].engine
        self.input_scene = Scene(dtype=scene.dtype)
        self.positions = engine._positions.cpu()
        self.powers = engine._powers.cpu()
        self.routes = 0

    def idle_group(self, idle):
        self.routes += 1
        # Sample unseen groups first, and periodically revisit idle peers.
        if self.routes % 16 == 0:
            return idle.popleft()
        index = min(idle, key=lambda i: self.history[i].single_ms or self.history[i].step_ms or 0.)
        idle.remove(index)
        return index

    def close(self):
        for worker in self.workers:
            worker.close()
        self.workers.clear()
        self.positions = self.powers = None


def prepare_profiles(scene, groups, profiles, max_batch_size, options):
    if profiles is None:
        profiles = {}
    if not isinstance(profiles, Mapping):
        raise TypeError("profiles must map names to coverage options")
    configs = {"default": dict(options, scene=scene, max_batch_size=max_batch_size)}
    for name, overrides in profiles.items():
        if not isinstance(name, str) or not name.strip() or name == "default":
            raise ValueError("Profile names must be nonempty strings other than 'default'")
        if not isinstance(overrides, Mapping):
            raise TypeError("Each profile must be a mapping of coverage options")
        if {"devices", "distributed", "devices_per_worker", "_geometry_cache", "groups", "cache"} & overrides.keys():
            raise ValueError("Profiles cannot override pool devices or cache")
        configs[name] = {**configs["default"], **overrides}

    # All captures must finish before any worker starts launching kernels.
    cache = {}
    return {name: CoverageProfile(groups=groups, cache=cache, **config) for name, config in configs.items()}

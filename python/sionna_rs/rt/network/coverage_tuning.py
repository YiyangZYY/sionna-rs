"""Measure fixed-grid Sionna RT-style coverage schedules on the selected devices."""

from dataclasses import dataclass
import math
from queue import SimpleQueue
from statistics import median
from time import perf_counter

import torch

from ..radio_map_solvers.budget import CoverageBudgetError
from ..scene import Scene
from .engine import _devices, _tile_budget


@dataclass(frozen=True)
class CoverageTrial:
    """Warm throughput and request latency, including queueing and input staging."""

    devices_per_worker: int
    max_batch_size: int
    maps_s: float | None = None
    p95_ms: float | None = None
    frames: int = 0
    batches: int = 0
    skipped: str | None = None


def _candidates(devices, sites, concurrency, cap):
    limit = min(cap, concurrency)
    sizes = [1]
    while sizes[-1] < limit:
        sizes.append(min(2 * sizes[-1], limit))
    for width in range(1, min(devices, sites) + 1):
        if devices % width == 0:
            for size in sizes:
                yield width, size


def _probe(pool, concurrency, frames):
    # Refill from completions, so a slow group cannot hold up faster peers.
    done = SimpleQueue()
    latencies = []
    start = perf_counter()
    for i in range(frames + concurrency):
        if i >= concurrency:
            future, duration = done.get()
            future.result()
            latencies.append(duration * 1000)
        if i < frames:
            sent = perf_counter()
            job = pool.submit(pool._positions)
            job.add_done_callback(lambda f, t=sent: done.put((f, perf_counter() - t)))
    return frames / (perf_counter() - start), latencies


def _measure(pool, concurrency, repeats):
    # Keep total work fixed across group widths, even with one outstanding job.
    wave = max(concurrency, sum(map(len, pool.groups)))
    _probe(pool, concurrency, wave)
    before = sum(pool.batches)
    count = 2 * wave
    rates, durations = [], []
    for _ in range(repeats):
        throughput, latencies = _probe(pool, concurrency, count)
        rates.append(throughput)
        durations.extend(latencies)
    durations.sort()
    return CoverageTrial(len(pool.groups[0]), pool.max_batch_size, median(rates),
                         durations[math.ceil(.95 * len(durations)) - 1],
                         count * repeats, sum(pool.batches) - before)


def _winner(trials):
    valid = [t for t in trials if t.skipped is None]
    if not valid:
        raise CoverageBudgetError("No device group and batch size fit the available coverage budget")
    return min(valid, key=lambda t: (-t.maps_s, t.p95_ms, t.max_batch_size, t.devices_per_worker))


def tune_pool(cls, scene, concurrency, devices, max_batch_size, max_pending, repeats, *,
              memory_budget=None, gpu_memory_utilization=None, **options):
    if not isinstance(scene, Scene):
        raise TypeError("Expected a Scene")
    if not scene.transmitters:
        raise ValueError("Scene must contain at least one transmitter")
    for name, value in (("concurrency", concurrency), ("max_pending", max_pending),
                        ("max_batch_size", max_batch_size), ("repeats", repeats)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if concurrency > max_pending:
        raise ValueError("concurrency must not exceed max_pending")
    if "devices_per_worker" in options:
        raise ValueError("tune selects devices_per_worker. Use EnginePool for fixed groups.")
    if options.get("profiles"):
        raise ValueError("Tune one workload at a time. Use EnginePool for multiple profiles.")
    if options.get("max_depth", 0) and not options.get("continuous"):
        max_batch_size = 1
    selected = _devices(scene, devices, False, limit_by_tx=False)
    # Keep the same budget throughout the probes, including the final rebuild.
    # Earlier trials may leave unused blocks in PyTorch's caching allocator.
    budget = _tile_budget(selected, memory_budget, gpu_memory_utilization)
    if selected[0].type == "cuda":
        devices = [device.index for device in selected]
        if budget is None:
            budget = min(torch.cuda.mem_get_info(device)[0] for device in selected)

    def prepare(width, batch):
        pool = cls(scene, devices=devices, devices_per_worker=width, max_batch_size=batch,
                   max_pending=max_pending, memory_budget=budget, **options)
        pool._full_batches_only = True
        return pool

    trials = []
    for width, batch in _candidates(len(selected), len(scene.transmitters), concurrency, max_batch_size):
        try:
            with prepare(width, batch) as candidate:
                trial = _measure(candidate, concurrency, repeats)
        except (CoverageBudgetError, torch.cuda.OutOfMemoryError) as error:
            trial = CoverageTrial(width, batch, skipped=str(error))
        trials.append(trial)

    best = _winner(trials)
    pool = prepare(best.devices_per_worker, best.max_batch_size)
    pool.tuning = tuple(trials)
    return pool

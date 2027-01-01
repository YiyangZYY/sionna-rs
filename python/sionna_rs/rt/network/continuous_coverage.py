"""Continuous TX batches for Sionna RT-style sampled planar coverage.

One iteration advances each active frame by a TX batch. Frames can be at
different offsets and still share a Jones launch for the same antenna array.
"""

from concurrent.futures import Future, wait
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field
from time import perf_counter
from typing import NamedTuple

import torch

from ..radio_map_solvers.budget import CoverageBudgetError, _bytes
from ..radio_map_solvers.coverage import CoverageAccumulator


@dataclass
class Frame:
    future: Future
    inputs: tuple
    offset: int = 0
    shards: list = field(default_factory=list)

    def stage(self, engine):
        pos, powers = self.inputs
        for shard in engine._shards:
            acc = CoverageAccumulator(len(shard.centers), dtype=pos.dtype, device=shard.device)
            self.shards.append((pos.to(shard.device, non_blocking=True),
                                powers.to(shard.device, non_blocking=True), acc))


class _Rows(NamedTuple):
    positions: torch.Tensor
    powers: torch.Tensor
    acc: CoverageAccumulator
    indices: torch.Tensor
    rotations: torch.Tensor
    weights: torch.Tensor | None


def _joined_gain(shard, array, rows):
    # Keep a separate TX row for every frame, even for repeated TX indices.
    if len(rows) == 1:
        row = rows[0]
        xyz = row.positions.index_select(0, row.indices)
        return shard.sampled_gain(array, row.rotations, xyz, row.weights)
    xyz = torch.cat([row.positions.index_select(0, row.indices) for row in rows])
    rotations = torch.cat([row.rotations for row in rows])
    weights = None if rows[0].weights is None else torch.cat([row.weights for row in rows])
    return shard.sampled_gain(array, rotations, xyz, weights)


def _advance(shard, array, rows):
    try:
        gain = _joined_gain(shard, array, rows)
    except torch.cuda.OutOfMemoryError:
        if len(rows) == 1:
            raise
    else:
        # Never retry a reduction after a partial update. Only the temporary
        # gain calculation above is safe to discard and recompute.
        start = 0
        for _, powers, acc, indices, _, _ in rows:
            stop = start + len(indices)
            rss = gain[start:stop].mul_(powers.index_select(0, indices)[:, None])
            acc.add_ordered_tile(rss, indices, slice(None))
            start = stop
        return 0
    # Drop the exception traceback and its intermediates before retrying.
    mid = len(rows) // 2
    return 1 + _advance(shard, array, rows[:mid]) + _advance(shard, array, rows[mid:])


@torch.no_grad()
def _step(index, shard, frames, limit, stream=None):
    with torch.cuda.stream(stream) if stream is not None else nullcontext():
        groups = {}
        for frame in frames:
            if frame.offset < len(shard.batches):
                array, indices, rotations, weights = shard.batches[frame.offset]
                groups.setdefault(array, []).append(_Rows(*frame.shards[index], indices, rotations, weights))
        return sum(_advance(shard, array, rows[i:i + limit]) for array, rows in groups.items()
                   for i in range(0, len(rows), limit))


class ContinuousCoverage:
    def __init__(self, engine, capacity, budget, fraction, options):
        self.engine = engine
        self.steps = max(len(s.batches) for s in engine._shards)
        plan = engine.estimate
        width = engine._positions.element_size()
        rays = min(65536, plan.tx_batch_size * options.get("samples_per_tx", 1024))
        # Estimate a full TX gain grid, transient Jones fields and pending
        # path siblings. Actual hit counts depend on geometry and materials.
        events = sum((options.get("specular_reflection", True), options.get("transmission", False),
                      options.get("diffuse_reflection", False)))
        pending = (events - 1) * (options["max_depth"] - 1)
        self.slot_bytes = plan.estimated_bytes + width * (
            plan.num_cells * plan.tx_batch_size + rays * (512 + 32 * pending)
        )
        if budget is not None:
            capacity = min(capacity, _bytes(budget) // self.slot_bytes)
            if not capacity:
                raise CoverageBudgetError("memory_budget cannot fit one continuous sampled frame")
        self.capacity = capacity
        self.fraction = fraction or .8
        self.cooldown = 0
        self.retry_limit = capacity

    def limit(self):
        limit = self.capacity
        if self.engine.devices[0].type == "cuda":
            free = min(torch.cuda.mem_get_info(d)[0] for d in self.engine.devices)
            limit = max(1, min(limit, int(free * self.fraction) // self.slot_bytes))
        if self.cooldown:
            limit = min(limit, self.retry_limit)
            self.cooldown -= 1
        return limit

    @torch.no_grad()
    def advance(self, frames, limit, streams):
        engine = self.engine
        with ExitStack() as stack:
            for stream in streams:
                stack.enter_context(torch.cuda.stream(stream))
            try:
                for frame in frames:
                    if not frame.shards:
                        frame.stage(engine)
                if engine._launchers is None:
                    retries = _step(0, engine._shards[0], frames, limit)
                else:
                    jobs = [engine._launchers.submit(_step, i, shard, frames, limit, streams[i])
                            for i, shard in enumerate(engine._shards)]
                    wait(jobs)
                    retries = sum(job.result() for job in jobs)
                if retries:
                    self.retry_limit = max(1, min(len(frames), limit) // 2)
                    self.cooldown = 8
                results = []
                for frame in frames:
                    frame.offset += 1
                    if frame.offset == self.steps:
                        metrics = engine._finish(engine._shards, [s[2] for s in frame.shards])
                        results.append((frame.future, engine._map(frame.shards[0][0], metrics)))
                return results, retries
            finally:
                for stream in streams:
                    stream.synchronize()


def drain(pool, config, index, jobs):
    """Refill at TX boundaries. An older different profile ends this wave."""
    worker = config.workers[index]
    trace = worker.continuous
    frames = [Frame(*job) for job in jobs]
    while frames:
        start = perf_counter()
        try:
            limit = trace.limit()
            with pool._lock:
                while len(frames) < limit and pool._queue:
                    future, name, inputs = pool._queue[0]
                    if pool._profiles[name] is not config:
                        break
                    pool._queue.popleft()
                    if future.set_running_or_notify_cancel():
                        frames.append(Frame(future, inputs))
            results, retries = trace.advance(frames, limit, worker.streams)
        except Exception as error:
            for frame in frames:
                frame.future.set_exception(error)
            return
        elapsed = (perf_counter() - start) * 1000
        with pool._lock:
            config.history[index].observe_step(len(frames), len(results), elapsed, limit, retries)
        frames = [frame for frame in frames if frame.offset < trace.steps]
        for future, result in results:
            future.set_result(result)

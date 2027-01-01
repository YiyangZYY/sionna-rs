"""Run independent Sionna RT-style coverage requests on one device group."""

from contextlib import ExitStack

import torch

from ..radio_map_solvers.budget import CoverageBudgetError, _bytes
from .continuous_coverage import ContinuousCoverage
from .engine import Engine, _tile_budget


class CoverageWorker:
    """One resident engine and an optional larger graph sharing its geometry."""

    # The submitting thread's inference_mode does not carry into the worker.
    # Stage into ordinary mutable tensors even if preparation ran inside it.
    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, scene, devices, batch_size, *, memory_budget=None, gpu_memory_utilization=None,
                 continuous=False, **options):
        if type(continuous) is not bool:
            raise TypeError("continuous must be a bool")
        capacity = batch_size
        if options.get("max_depth", 0):
            batch_size = 1  # Surviving rays vary by frame and cannot replay a fixed batch.
        budget = _tile_budget(devices, memory_budget, gpu_memory_utilization)
        if budget is not None and batch_size > 1:
            # Both replay buffers live for the session. Conservatively budget
            # one single-frame plan and one plan per slot of the larger graph.
            budget = _bytes(budget) // (batch_size + 1)
            if not budget:
                raise CoverageBudgetError("memory_budget cannot cover the batch buffers")
        indices = [d.index for d in devices] if devices[0].type == "cuda" else None
        self.engine = Engine(scene, devices=indices, memory_budget=budget, **options)
        self.continuous = None
        if continuous and options.get("max_depth", 0):
            self.continuous = ContinuousCoverage(self.engine, capacity, memory_budget, gpu_memory_utilization, options)
            capacity = self.continuous.capacity
        else:
            capacity = batch_size
        self.batch_size = capacity
        self.batched = []
        if batch_size > 1:
            self.batched = [shard.for_batch(batch_size) for shard in self.engine._shards]
        self.streams = []
        self.staging = None
        if indices is not None and self.continuous is None:
            # A single pinned input block feeds every GPU in the group.
            self.staging = tuple(torch.empty((batch_size, *t.shape), dtype=t.dtype,
                                             device="cpu", pin_memory=True)
                                 for t in (self.engine._positions, self.engine._powers))
        for device in devices:
            if device.type == "cuda":
                stream = torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream(device))
                self.streams.append(stream)

    def _inputs(self, requests):
        # Reuse the fixed capture for a partial batch. Ignore the extra outputs.
        single = len(requests) == 1
        padded = requests if single else requests + [requests[-1]] * (self.batch_size - len(requests))
        if self.staging is None:
            return requests[0] if single else tuple(torch.stack(rows) for rows in zip(*padded, strict=True))
        if single:
            return tuple(dst[0].copy_(src) for dst, src in zip(self.staging, requests[0], strict=True))
        for dst, rows in zip(self.staging, zip(*padded, strict=True), strict=True):
            torch.stack(rows, out=dst)
        return self.staging

    def _solve(self, requests):
        engine = self.engine
        positions, powers = self._inputs(requests)
        if len(requests) == 1:
            metrics = engine._metrics(positions, powers, engine._shards)
            return [engine._map(engine._shards[0].positions, metrics)]
        metrics = engine._metrics(positions, powers, self.batched)
        columns = [field.view(-1, self.batch_size) for field in metrics]
        return [engine._map(self.batched[0].positions[i], [column[:, i].clone() for column in columns])
                for i in range(len(requests))]

    @torch.no_grad()
    def solve(self, requests):
        with ExitStack() as stack:
            for stream in self.streams:
                stack.enter_context(torch.cuda.stream(stream))
            try:
                return self._solve(requests)
            finally:
                # Finish our own copies and kernels even if a later tile failed.
                for stream in self.streams:
                    stream.synchronize()

    def close(self):
        self.staging = None
        self.batched.clear()
        self.engine.close()
        self.streams.clear()

"""Run independent Sionna RT-style coverage requests on one device group."""

from contextlib import ExitStack

import torch

from ..radio_map_solvers.budget import _bytes
from .engine import Engine, _tile_budget


class CoverageWorker:
    """One resident engine and an optional larger graph sharing its geometry."""

    # The submitting thread's inference_mode does not carry into the worker.
    # Stage into ordinary mutable tensors even if preparation ran inside it.
    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, scene, devices, batch_size, *, memory_budget=None, gpu_memory_utilization=None,
                 **options):
        budget = _tile_budget(devices, memory_budget, gpu_memory_utilization)
        if budget is not None and batch_size > 1:
            # Both replay buffers live for the session. Conservatively budget
            # one single-frame plan and one plan per slot of the larger graph.
            budget = _bytes(budget) // (batch_size + 1)
        indices = [d.index for d in devices] if devices[0].type == "cuda" else None
        self.engine = Engine(scene, devices=indices, memory_budget=budget, **options)
        self.batch_size = batch_size
        self.batched = []
        if batch_size > 1:
            self.batched = [shard.for_batch(batch_size) for shard in self.engine._shards]
        self.streams = []
        for device in devices:
            if device.type == "cuda":
                stream = torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream(device))
                self.streams.append(stream)

    def _solve(self, requests):
        engine = self.engine
        device = engine.devices[0]
        if len(requests) == 1:
            pos, powers = requests[0]
            return [engine._frame(pos.to(device), powers.to(device))]

        # Reuse the fixed capture for a partial batch. Ignore the extra outputs.
        padded = requests + [requests[-1]] * (self.batch_size - len(requests))
        positions, powers = (torch.stack(rows).to(device) for rows in zip(*padded, strict=True))
        metrics = engine._metrics(positions, powers, self.batched)
        columns = [field.view(-1, self.batch_size) for field in metrics]
        return [engine._map(positions[i], [column[:, i].clone() for column in columns])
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
        self.batched.clear()
        self.engine.close()
        self.streams.clear()

"""Repeated planar coverage following Sionna RT 2.2.1 radio_map_solver.py."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from numbers import Real

import torch

from sionna_rs import _native
from ..radio_devices.transmitter_config import _tensor
from ..radio_map_solvers.budget import estimate_coverage
from ..radio_map_solvers.coverage import CoverageAccumulator
from ..radio_map_solvers.coverage_map import CoverageMap
from ..radio_map_solvers.radio_map_solver import _measurement_grid
from ..radio_map_solvers.transmitter_batches import transmitter_batches
from ..scene import Scene
from ..utils.misc import dbm_to_watt
from .coverage_shard import CoverageShard
from .rank_check import rank_check, scene_fields
from .sampled_coverage import Propagation, trace_on_stream


def _devices(scene, devices, distributed, *, limit_by_tx=True):
    if distributed and devices is not None:
        raise ValueError("distributed=True uses the scene device on each rank. Omit devices.")
    if devices is None:
        device = scene.device
        if device.type == "cuda" and not _native.HAS_CUDA:
            raise RuntimeError("A CUDA scene requires a CUDA build")
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        return (device,)
    if isinstance(devices, str) and devices == "auto":
        count = torch.cuda.device_count() if _native.HAS_CUDA and torch.cuda.is_available() else 0
        if not count:
            return (torch.device("cpu"),)
        devices = list(range(min(count, len(scene.transmitters)) if limit_by_tx else count))
    if not isinstance(devices, (list, tuple)) or not devices or any(
        type(i) is not int or i < 0 for i in devices
    ) or len(set(devices)) != len(devices):
        raise ValueError("devices must be 'auto' or a nonempty list of distinct CUDA indices")
    if not _native.HAS_CUDA or max(devices) >= torch.cuda.device_count():
        raise RuntimeError("Requested CUDA devices are unavailable or the build lacks CUDA")
    return tuple(torch.device("cuda", i) for i in devices)


def _tile_budget(devices, memory_budget, fraction):
    if fraction is None:
        return memory_budget
    if memory_budget is not None:
        raise ValueError("Choose either memory_budget or gpu_memory_utilization")
    if isinstance(fraction, bool) or not isinstance(fraction, Real) or not 0 < fraction <= 1:
        raise ValueError("gpu_memory_utilization must be in (0, 1]")
    if devices[0].type == "cpu":
        return None
    free = min(torch.cuda.mem_get_info(device)[0] for device in devices)
    return int(free * fraction)


@torch.no_grad()
def _frame_inputs(scene, default_pos, default_power, positions, powers_dbm, *, sequence):
    pos = default_pos if positions is None else _tensor(scene, positions, "positions")
    count = len(default_pos)
    if sequence:
        if pos.ndim != 3 or pos.shape[1:] != (count, 3):
            raise ValueError(f"positions must have shape [frames, {count}, 3]")
    elif pos.shape != (count, 3):
        raise ValueError(f"positions must have shape [{count}, 3]")
    powers = default_power
    if powers_dbm is not None:
        powers = dbm_to_watt(_tensor(scene, powers_dbm, "powers_dbm"))
        if powers.ndim == 0:
            powers = powers.expand(count)
        if powers.shape != (count,) and not (sequence and powers.shape == pos.shape[:2]):
            raise ValueError("powers_dbm must be scalar, [TX] or one [TX] row per frame")
    return pos, powers


class Engine:
    """Prepare a fixed scene for repeated coverage with moving transmitters.

    The default uses the scene device. Pass devices=[0, 1] or "auto" for
    single-process GPU sharding, or distributed=True on every rank of an
    existing process group. All ranks must supply the same scene and frames.
    Distributed engines compare input digests at preparation and once per
    solve or simulation block. Every rank must enter each call in order.
    Grids, beams, orientations and default TX state are frozen at preparation.
    gpu_memory_utilization sizes tiles from a fraction of the least free
    GPU memory at startup. This estimate excludes geometry, CUDA graph pools,
    inputs and retained outputs. It has no effect on CPU.
    A positive max_depth enables eager Jones tracing with optional slab
    transmission and diffuse reflection. Budget estimates cover direct
    tiles only. Sampled rays require additional memory.
    Use one caller and one stream per device. Close after the last frame.
    """

    @torch.no_grad()
    def __init__(self, scene: Scene, *, size, center=None, orientation=None, cell_size=(10., 10.),
                 devices=None, distributed=False, cuda_graph=True, precoding_vec=None,
                 tx_batch_size=None, cell_batch_size=None, memory_budget=None,
                 gpu_memory_utilization=None, max_depth=0, samples_per_tx=1024, los=True,
                 specular_reflection=True, transmission=False, diffuse_reflection=False,
                 seed=42, _geometry_cache=None):
        if not isinstance(scene, Scene):
            raise TypeError("Expected a Scene")
        if not isinstance(distributed, bool):
            raise TypeError("distributed must be a bool")
        with rank_check(scene.device, "prepare") if distributed else nullcontext() as fields:
            if not isinstance(cuda_graph, bool):
                raise TypeError("cuda_graph must be a bool")
            if not scene.transmitters:
                raise ValueError("Scene must contain at least one transmitter")
            propagation = Propagation(max_depth, samples_per_tx, los, specular_reflection,
                                      transmission, diffuse_reflection, seed)
            self.devices = _devices(scene, devices, distributed)
            if max_depth and tx_batch_size is None:
                tx_batch_size = 16
            budget = _tile_budget(self.devices, memory_budget, gpu_memory_utilization)
            plan = estimate_coverage(scene, size=size, cell_size=cell_size, memory_budget=budget,
                                     tx_batch_size=tx_batch_size, cell_batch_size=cell_batch_size)
            self.estimate = plan
            self._distributed = distributed
            grid = _measurement_grid(scene, None, center, orientation, size, cell_size)
            self.tx_names = grid.tx_names
            primary = self.devices[0]
            self._positions = grid.tx_positions.to(primary)
            self._powers = grid.tx_powers.to(primary)
            self._centers = grid.cell_centers.to(primary)
            self._vectors = (grid.to_world[:, :2].T * grid.cell_size[:, None]).to(primary)
            self._noise = scene.thermal_noise_power
            arrays = [tx.array if tx.array is not None else scene.tx_array for tx in scene.transmitters.values()]
            self._shards = []
            cache = {} if _geometry_cache is None else _geometry_cache
            for rank, device in enumerate(self.devices):
                batches = transmitter_batches(scene, arrays, precoding_vec, plan.tx_batch_size,
                                               distributed, shard=(rank, len(self.devices)))
                self._shards.append(CoverageShard(scene, grid, batches, device, plan.cell_batch_size,
                                                  cuda_graph, propagation, cache))
            if distributed:
                fields.update(scene_fields(scene, grid, arrays, precoding_vec, propagation))
        self._signature = fields["signature"] if distributed else None
        self._launchers = None
        if max_depth and len(self.devices) > 1:
            self._launchers = ThreadPoolExecutor(max_workers=len(self.devices), thread_name_prefix="rays")

    def _check_open(self):
        if not self._shards:
            raise RuntimeError("Engine is closed")

    @torch.no_grad()
    def _metrics(self, positions, powers, shards):
        self._check_open()
        # Stage all peer copies before queueing work on the primary GPU.
        for shard in shards:
            shard.stage(positions, powers)
        if self._launchers is None:
            partial = [shard.trace() for shard in shards]
        else:
            # Host-side hit compaction on one device must not stall the others.
            jobs = [self._launchers.submit(trace_on_stream, shard, torch.cuda.current_stream(shard.device))
                    for shard in shards]
            wait(jobs)
            partial = [job.result() for job in jobs]
        return self._finish(shards, partial)

    def _finish(self, shards, partial):
        cells = self._centers.shape[:-1].numel() * shards[0].frames
        if len(partial) == 1:
            acc = partial[0]
        else:
            acc = CoverageAccumulator(cells, dtype=self._positions.dtype, device=self.devices[0])
            for summary in partial:
                acc.merge_shard(summary)
        index, rss, other, sinr = acc.finish(self._noise, distributed=self._distributed)
        # Local finish can return aliases of the captured best and interference.
        if len(partial) == 1 and shards[0].graph is not None and not self._distributed:
            rss, other = rss.clone(), other.clone()
        return index, rss, other, sinr

    def _map(self, positions, metrics):
        shape = self._centers.shape[:-1]
        return CoverageMap(self.tx_names, positions.clone(), self._centers.clone(),
                           *(x.reshape(shape) for x in metrics),
                           cell_vectors=self._vectors.clone(), thermal_noise_power=self._noise)

    @torch.no_grad()
    def _frame(self, positions, powers):
        return self._map(positions, self._metrics(positions, powers, self._shards))

    def _inputs(self, positions, powers_dbm, *, sequence):
        self._check_open()
        scene = self._shards[0].scene
        operation = "simulate" if sequence else "solve"
        with rank_check(scene.device, operation) if self._distributed else nullcontext() as fields:
            pos, powers = _frame_inputs(scene, self._positions, self._powers, positions, powers_dbm,
                                        sequence=sequence)
            if self._distributed:
                fields.update(engine=self._signature, positions=pos, powers=powers)
        return pos, powers

    def solve(self, positions=None, *, powers_dbm=None) -> CoverageMap:
        """Solve one frame in scene order. Omitted values use the initial snapshot."""
        return self._frame(*self._inputs(positions, powers_dbm, sequence=False))

    def simulate(self, positions, *, powers_dbm=None) -> Iterator[CoverageMap]:
        """Yield frames from [frames, TX, 3] metres and optional scalar, [TX] or [frames, TX] dBm.

        Keep inputs unchanged while iterating. Frames are validated together
        and traced one at a time. Use solve() for a live stream.
        """
        frames, powers = self._inputs(positions, powers_dbm, sequence=True)
        for i, frame in enumerate(frames):
            yield self._frame(frame, powers[i] if powers.ndim == 2 else powers)

    def close(self):
        """Release the snapshot and graph buffers. Caller-owned process groups stay alive."""
        if self._launchers is not None:
            self._launchers.shutdown()
        self._shards.clear()
        self._positions = self._powers = self._centers = self._vectors = None

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

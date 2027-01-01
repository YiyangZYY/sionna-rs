"""Resident direct and sampled tiles using Sionna RT 2.2.1 radio_map_solver.py conventions.

Only the direct device-local trace is captured. Positions and power are copied into
stable buffers before replay and cross-device reductions follow it.
"""

from contextlib import nullcontext
from copy import copy, deepcopy

import torch

from ..antenna_array import AntennaArray
from ..radio_map_solvers.coverage import CoverageAccumulator
from ..radio_map_solvers.precoding import tx_rotations
from ..radio_map_solvers.radio_map_solver import _los_gain
from ..scene import Scene


def _array(array, device):
    if array is None:
        return None
    positions = array.normalized_positions.detach().to(device, copy=True)
    return AntennaArray(deepcopy(array.antenna_pattern), positions, dtype=positions.dtype, device=device)


def _geometry(source, device):
    """Keep an independent copy of just the BVH needed for segment visibility."""
    scene = Scene(device=device, dtype=source.dtype, frequency=source.frequency,
                  bandwidth=source.bandwidth, temperature=source.temperature)
    scene.rx_array = _array(source.rx_array, device)
    scene._bvh = {key: value.detach().to(device, copy=True) for key, value in source.bvh.items()
                  if isinstance(value, torch.Tensor)}
    scene._num_bvh_faces = len(scene._bvh["tri_v0"])
    scene._bvh_dirty = False
    return scene


class CoverageShard:
    """One disjoint set of global transmitter rows on a fixed planar grid."""

    def __init__(self, scene, grid, batches, device, tile, capture, propagation, cache):
        self.device = device
        self.tile = tile
        self.frames = 1
        self.graph = None
        key = (id(scene), device)
        if key not in cache:
            cache[key] = _geometry(scene, device)
        self.scene = cache[key]
        self.los = propagation.los
        self.sampled = None
        if propagation.max_depth and self.scene._num_bvh_faces:
            self.sampled = propagation.prepare(scene, self.scene, grid)
        self.centers = grid.cell_centers.reshape(-1, 3).to(device)
        self.positions = grid.tx_positions.to(device, copy=True)
        self.powers = grid.tx_powers.to(device, copy=True)
        arrays = {}
        self.batches = []
        for array, sites, indices, weights in batches:
            if array not in arrays:
                arrays[array] = _array(array, device)
            rotations = tx_rotations(sites, grid.tx_positions).to(device)
            if weights is not None:
                weights = weights.detach().to(device, copy=True)
            self.batches.append((arrays[array], indices.to(device), rotations, weights))
        if capture and not propagation.max_depth and device.type == "cuda" and self.batches:
            with torch.cuda.device(device):
                self._capture()

    def for_batch(self, frames):
        """Reuse the BVH and grid with a separate fixed-size replay buffer."""
        batch = copy(self)
        batch.frames = frames
        batch.positions = self.positions.repeat(frames, 1, 1)
        batch.powers = self.powers.repeat(frames, 1)
        batch.batches = [
            (array, indices, rotations.repeat(frames, 1, 1),
             None if weights is None else weights.repeat(frames, 1))
            for array, indices, rotations, weights in self.batches
        ]
        if self.graph is not None:
            with torch.cuda.device(self.device):
                batch._capture()
        return batch

    def sampled_gain(self, array, rotations, positions, weights):
        # Hit cells are data-dependent. Keep one TX batch of gains until
        # all branches have contributed, then reduce the powers once.
        gain = self.centers.new_zeros((len(positions), len(self.centers)))
        if self.los:
            for start in range(0, len(self.centers), self.tile):
                tile = slice(start, start + self.tile)
                gain[:, tile] = _los_gain(self.scene, array, rotations, positions, self.centers[tile], weights)
        if self.sampled is not None:
            plane, launch = self.sampled
            launch.add(self.scene, plane, gain, array, weights, positions=positions, rotations=rotations)
        return gain

    def _trace(self):
        acc = CoverageAccumulator(len(self.centers) * self.frames, dtype=self.scene.dtype, device=self.device)
        for array, indices, rotations, weights in self.batches:
            positions = self.positions.index_select(-2, indices).reshape(-1, 3)
            powers = self.powers.index_select(-1, indices).reshape(-1, 1)
            if self.sampled is not None or not self.los:
                gain = self.sampled_gain(array, rotations, positions, weights)
                acc.add_ordered_tile(gain * powers, indices, slice(None))
                continue
            for start in range(0, len(self.centers), self.tile):
                cells = self.centers[start:start + self.tile]
                rss = _los_gain(self.scene, array, rotations, positions, cells, weights) * powers
                if self.frames > 1:
                    # Trace [frame * TX, cell], reduce TX for each (cell, frame).
                    rss = rss.view(self.frames, len(indices), len(cells)).permute(1, 2, 0).reshape(len(indices), -1)
                offset = start * self.frames
                acc.add_ordered_tile(rss, indices, slice(offset, offset + rss.shape[1]))
        return acc

    def _capture(self):
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._trace()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.summary = self._trace()

    def stage(self, positions, powers):
        self.positions.copy_(positions, non_blocking=True)
        self.powers.copy_(powers, non_blocking=True)

    def trace(self):
        with torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext():
            if self.graph is None:
                return self._trace()
            self.graph.replay()
            return self.summary

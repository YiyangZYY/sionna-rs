"""Estimate direct-coverage working memory before tracing a planar Sionna RT grid."""

from dataclasses import dataclass
import math
import re

import torch


class CoverageBudgetError(ValueError):
    """The requested coverage tile cannot fit the working-set estimate."""


@dataclass(frozen=True)
class CoverageEstimate:
    num_cells: int
    num_tx: int
    full_gain_bytes: int
    estimated_bytes: int
    tx_batch_size: int
    cell_batch_size: int


def _bytes(value):
    if type(value) is int and value > 0:
        return value
    if isinstance(value, str):
        match = re.fullmatch(r"([1-9][0-9]*)\s*(KiB|MiB|GiB)", value.strip())
        if match:
            return int(match[1]) * {"KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}[match[2]]
    raise ValueError("memory_budget must be positive bytes or a size such as '512MiB'")


def estimate_coverage(scene, *, size, cell_size=(10., 10.), memory_budget=None,
                      tx_batch_size=None, cell_batch_size=None, cached_tx=0):
    """Plan a single LoS tile. Excludes BVH, allocator reserves and external programs."""
    for n in (tx_batch_size, cell_batch_size):
        if n is not None and (type(n) is not int or n < 1):
            raise ValueError("Batch sizes must be positive integers")
    dims = []
    for value in (size, cell_size):
        if value is None:
            raise ValueError("Specify size and cell_size for the planar memory estimate")
        pair = torch.as_tensor(value, dtype=scene.dtype).flatten().tolist()
        if len(pair) != 2 or any(v <= 0 or not math.isfinite(v) for v in pair):
            raise ValueError("size and cell_size must be positive finite pairs")
        dims.append(pair)
    cells = math.prod(math.ceil(s / step) for s, step in zip(*dims, strict=True))
    arrays = [tx.array if tx.array is not None else scene.tx_array for tx in scene.transmitters.values()]
    if not arrays or any(a is None for a in arrays):
        raise ValueError("Every transmitter needs an array for the memory estimate")
    count = len(arrays)
    ports = max(array.num_ant for array in arrays)
    width = torch.empty((), dtype=scene.dtype).element_size()
    # Include grid/accumulators, site tensors, optional cached gain layers, and
    # per-ray geometry, BVH input copies, steering and polarization temporaries.
    # Full solves also assemble the current adjustable TX batch before
    # publishing it into the permanent gain layers.
    scratch_tx = min(cached_tx, tx_batch_size or 128)
    fixed = width * (cells * (40 + cached_tx + scratch_tx) + count * (32 + 2 * ports))
    pair_bytes = width * (64 + 12 * ports)
    sites = min(count, tx_batch_size or 128)
    tile = min(cells, cell_batch_size or 4096)
    if memory_budget is not None:
        pairs = (_bytes(memory_budget) - fixed) // pair_bytes
        if pairs < 1:
            raise CoverageBudgetError("memory_budget cannot cover the grid and site state. Reduce the grid or cache.")
        if cell_batch_size is None:
            tile = min(tile, max(1, pairs // sites))
        if tx_batch_size is None:
            sites = min(sites, max(1, pairs // tile))
        if sites * tile > pairs:
            raise CoverageBudgetError("Explicit batch sizes exceed memory_budget")
    return CoverageEstimate(cells, count, width * count * cells, fixed + sites * tile * pair_bytes,
                            sites, tile)

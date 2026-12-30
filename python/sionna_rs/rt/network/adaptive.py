"""Per-transmitter refinement of Sionna RT 2.2.1 planar radio map samples."""

from copy import copy
from dataclasses import dataclass
import math

import torch

from ..radio_map_solvers.coverage import CoverageAccumulator
from ..radio_map_solvers.coverage_map import CoverageMap
from ..radio_map_solvers.radio_map_solver import RadioMapSolver, _measurement_grid
from ..radio_map_solvers.transmitter_batches import transmitter_batches


@dataclass(frozen=True)
class AdaptiveCoverage:
    """Final coverage and per-transmitter diagnostics, keyed by sector name."""

    coverage: CoverageMap
    samples_per_tx: dict[str, int]
    launched: dict[str, int]
    relative_change: dict[str, float]
    converged: dict[str, bool]


def _refine(scene, txs, weights, options, initial, limit, tolerance, stats):
    """Refine unresolved rows only. Each lattice replaces the previous one."""
    solver = RadioMapSolver()
    part = copy(scene)
    part._transmitters = {tx.name: tx for tx in txs}
    beam = weights if weights is not None else "element"
    # Exact components cannot inform sampling convergence. Evaluate them once.
    gain = None
    if (options.get("los", True) or options.get("diffraction", False)
            or options.get("edge_diffraction") or options.get("reflected_diffraction")):
        exact = options | dict(samples_per_tx=0, diffuse_reflection=False,
                               refraction=False, transmission=False)
        gain = solver(part, precoding_vec=beam, **exact).path_gain.flatten(1)
    sampled = options | dict(los=False, diffraction=False, edge_diffraction=False, reflected_diffraction=False)
    previous = None
    active = list(range(len(txs)))
    samples, launched = initial, 0
    while active:
        part._transmitters = {txs[i].name: txs[i] for i in active}
        current = solver(part, precoding_vec=beam, samples_per_tx=samples, **sampled).path_gain.flatten(1)
        launched += samples
        if previous is None:
            if gain is None:
                gain = torch.zeros_like(current)
        else:
            norm = torch.maximum(previous.sum(1), current.sum(1))
            change = (current - previous).abs().sum(1) / norm
            # Two empty estimates cannot establish convergence in a shadow.
            change = torch.where(norm > 0, change, torch.inf)
            finished, remaining = [], []
            for j, error in enumerate(change.tolist()):
                if error <= tolerance or samples == limit:
                    stats[txs[active[j]].name] = (samples, launched, error, error <= tolerance)
                    finished.append(j)
                else:
                    remaining.append(j)
            if finished:
                rows = [active[j] for j in finished]
                gain[rows] += current[finished]
                active = [active[j] for j in remaining]
                current = current[remaining]
                if weights is not None:
                    beam = weights[active]
        previous = current
        samples = min(2 * samples, limit)
    return gain


@torch.no_grad()
def adaptive_coverage(scene, *, initial_samples=1024, max_samples=65536, rtol=.05,
                      tx_batch_size=16, precoding_vec=None, **options):
    """Estimate sampled path gains by successive Fibonacci lattices."""
    if type(initial_samples) is not int or type(max_samples) is not int or not 0 < initial_samples < max_samples:
        raise ValueError("Require positive integers initial_samples < max_samples")
    if type(rtol) not in (float, int) or not math.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("rtol must be between zero and one")
    if type(tx_batch_size) is not int or tx_batch_size < 1:
        raise ValueError("tx_batch_size must be a positive integer")
    unsupported = options.keys() & {"distributed", "output", "measurement_surface", "samples_per_tx", "memory_budget"}
    if unsupported:
        raise ValueError(f"Unsupported adaptive coverage options: {sorted(unsupported)}")
    options.setdefault("max_depth", 1)
    options.setdefault("refraction", options.get("transmission", False))
    options.setdefault("reflection_model", "jones")
    if options["max_depth"] < 1 or not (options.get("specular_reflection", True)
                                       or options.get("transmission") or options.get("diffuse_reflection")):
        raise ValueError("Adaptive sampling requires a positive depth and a sampled propagation component")
    arrays = [tx.array if tx.array is not None else scene.tx_array for tx in scene.transmitters.values()]
    if not arrays or any(array is None for array in arrays):
        raise ValueError("Supply at least one transmitter and an array for each transmitter")
    grid = _measurement_grid(scene, None, options.get("center"), options.get("orientation"),
                             options.get("size"), options.get("cell_size", (10., 10.)))
    shape = grid.cell_centers.shape[:-1]
    summary = CoverageAccumulator(math.prod(shape), dtype=scene.dtype, device=scene.device)
    stats = {}
    _ = scene.bvh
    for _, txs, indices, weights in transmitter_batches(scene, arrays, precoding_vec, tx_batch_size, False):
        gain = _refine(scene, txs, weights, options, initial_samples, max_samples, rtol, stats)
        summary.add(gain * grid.tx_powers[indices, None], indices)
    metrics = summary.finish(scene.thermal_noise_power)
    coverage = CoverageMap(
        grid.tx_names, grid.tx_positions, grid.cell_centers, *(v.reshape(shape) for v in metrics),
        cell_vectors=grid.to_world[:, :2].T * grid.cell_size[:, None],
        thermal_noise_power=scene.thermal_noise_power,
    )
    columns = [{name: stats[name][i] for name in grid.tx_names} for i in range(4)]
    return AdaptiveCoverage(coverage, *columns)

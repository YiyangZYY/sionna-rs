"""Per-site received power along receiver tracks.

Extends Sionna RT 2.2.1's `sionna/rt/radio_map_solvers/radio_map_solver.py`
and `planar_radio_map.py` with explicit time and user axes. Map samples
outside the measurement plane count as outages, including height changes.
"""

from __future__ import annotations

import warnings

import torch
from torch import Tensor

from sionna_rs.rt.radio_map_solvers.planar_radio_map import PlanarRadioMap
from sionna_rs.rt.radio_map_solvers.radio_map_solver import _los_gain
from sionna_rs.rt.radio_map_solvers.transmitter_batches import transmitter_batches
from sionna_rs.rt.scene import Scene
from sionna_rs.rt.utils.misc import dbm_to_watt


def _real(source, value, name):
    tensor = torch.as_tensor(value, device=source.device)
    if tensor.is_complex() or tensor.dtype == torch.bool:
        raise ValueError(f"{name} must contain real numbers")
    return tensor.to(source.dtype)


def _powers(source, powers_dbm, steps, num_tx):
    if powers_dbm is None:
        if isinstance(source, PlanarRadioMap):
            return source.tx_powers
        dbm = torch.stack([
            tx.power_dbm.to(device=source.device, dtype=source.dtype).reshape(())
            for tx in source.transmitters.values()
        ])
    else:
        dbm = _real(source, powers_dbm, "powers_dbm")
        if dbm.shape not in ((num_tx,), (steps, num_tx)):
            raise ValueError("powers_dbm must have shape [tx] or [steps, tx]")
    watts = dbm_to_watt(dbm)
    if not torch.isfinite(watts).all():
        raise ValueError("powers_dbm must produce finite watts")
    return watts.reshape(-1, 1, num_tx)


def _direct(scene, points, gains, precoding_vec, tx_batch, point_batch):
    txs = scene.transmitters.values()
    arrays = [tx.array if tx.array is not None else scene.tx_array for tx in txs]
    if any(array is None for array in arrays):
        raise ValueError("Set scene.tx_array or supply an array for every transmitter")
    if precoding_vec is None and any(array.num_ant > 1 for array in arrays):
        warnings.warn("Without precoding_vec, trajectory_rss uses the element pattern only.",
                      UserWarning, stacklevel=3)
    for array, sites, indices, beams in transmitter_batches(scene, arrays, precoding_vec, tx_batch, False):
        origins = torch.stack([tx.position.to(points) for tx in sites])
        for start in range(0, len(points), point_batch):
            tile = slice(start, start + point_batch)
            values = _los_gain(scene, array, sites, origins, points[tile], beams)
            gains[tile].index_copy_(1, indices, values.T)


def _sample(rmap, points, gains, tx_batch, point_batch):
    ny, nx = rmap.cells_per_dim
    # The grid expands to whole cells, even for a non-integral requested size.
    half_size = rmap.cell_size * points.new_tensor([nx, ny]) * 0.5
    flat = rmap.path_gain.flatten(1)
    for start in range(0, len(points), point_batch):
        tile = slice(start, start + point_batch)
        local = (points[tile] - rmap.center) @ rmap.to_world
        x, y = ((local[:, :2] + half_size) / rmap.cell_size).floor().long().unbind(-1)
        # Allow roundoff when rotating world-space cell centers back to the plane.
        scale = points[tile].abs().amax(-1) + rmap.center.abs().amax()
        tolerance = (16 * torch.finfo(local.dtype).eps * scale).clamp_min(1e-5)
        inside = (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (local[:, 2].abs() <= tolerance)
        index = torch.where(inside, y * nx + x, 0)
        for row in range(0, rmap.num_tx, tx_batch):
            group = slice(row, row + tx_batch)
            values = flat[group].index_select(1, index)
            gains[tile, group] = values.T.masked_fill(~inside[:, None], 0.)


def trajectory_rss(
    scene_or_map: Scene | PlanarRadioMap,
    positions: Tensor,
    *,
    powers_dbm: Tensor | None = None,
    precoding_vec=None,
    tx_batch_size: int | None = None,
    point_batch_size: int | None = None,
) -> Tensor:
    """Evaluate RSS [W] of shape [steps, users, tx] along world-space tracks.

    Supply positions in metres as [steps, users, 3]. With a Scene, compute
    LoS at each point using its existing BVH and the same beam conventions
    as RadioMapSolver. With a full PlanarRadioMap, sample each containing
    cell including any reflected power. The grid includes its lower edges
    and excludes its upper edges. Off-plane and out-of-grid samples give
    zero watts. Cell selection has no position gradients.

    TX order follows the scene registry or the map's tx_names. Override
    the source powers with [tx] or [steps, tx] dBm, using -inf to mute.
    No scene or map state is changed. Batch sizes limit intermediate
    queries across sites and flattened (step, user) points.
    """
    source = scene_or_map
    if not isinstance(source, (Scene, PlanarRadioMap)):
        raise TypeError("Expected a Scene or a full PlanarRadioMap with per-site gains")
    for name, size in (("tx_batch_size", tx_batch_size), ("point_batch_size", point_batch_size)):
        if size is not None and (type(size) is not int or size <= 0):
            raise ValueError(f"{name} must be a positive integer")
    tracks = _real(source, positions, "positions")
    if tracks.ndim != 3 or tracks.shape[-1] != 3 or not tracks.numel():
        raise ValueError("positions must have nonempty shape [steps, users, 3]")
    if not torch.isfinite(tracks).all():
        raise ValueError("positions must be finite")
    steps, users, _ = tracks.shape
    num_tx = len(source.transmitters) if isinstance(source, Scene) else source.num_tx
    if not num_tx:
        raise ValueError("At least one transmitter is required")
    watts = _powers(source, powers_dbm, steps, num_tx)
    points = tracks.reshape(-1, 3)
    gains = tracks.new_empty((len(points), num_tx))
    tx_batch, point_batch = tx_batch_size or num_tx, point_batch_size or len(points)
    if isinstance(source, Scene):
        _direct(source, points, gains, precoding_vec, tx_batch, point_batch)
    else:
        if precoding_vec is not None:
            raise ValueError("Set precoding_vec when solving the map")
        _sample(source, points, gains, tx_batch, point_batch)
    return gains.reshape(steps, users, num_tx) * watts

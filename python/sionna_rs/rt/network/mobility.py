"""Stream Sionna RT 2.2.1 direct-link RSS into the SYS handover policy."""

import math

import torch

from ...sys.mobility import _demand, _metrics, _policy
from ..radio_map_solvers.coverage import CoverageAccumulator
from ..radio_map_solvers.radio_map_solver import _los_tiles
from ..radio_map_solvers.trajectory import _powers, _real
from ..radio_map_solvers.transmitter_batches import transmitter_batches


def simulate_tracks(scene, positions, **options):
    """Compute the entire history as one block."""
    return next(iter_simulate_tracks(scene, positions, chunk_size=None, **options))


@torch.no_grad()
def iter_simulate_tracks(
    scene, positions, *, chunk_size, powers_dbm=None, precoding_vec=None,
    tx_batch_size=128, point_batch_size=4096,
    hysteresis_db=0., trigger_steps=1, min_rss_dbm=-math.inf, demand_bps=None,
):
    """Use all TXs at every step without storing a [steps, users, TX] tensor.

    Power overrides are [TX] or [steps, TX] in scene order. Interference
    includes every transmitter except the serving one, even during a delayed
    handover. Airtime is shared across all users of a sector.
    """
    for name, size in (("tx_batch_size", tx_batch_size), ("point_batch_size", point_batch_size)):
        if type(size) is not int or size < 1:
            raise ValueError(f"{name} must be a positive integer")
    # Preserve the input's device and dtype until a particular block is needed.
    tracks = positions if torch.is_tensor(positions) else torch.as_tensor(positions)
    if tracks.ndim != 3 or tracks.shape[-1] != 3 or not tracks.numel():
        raise ValueError("positions must have finite, nonempty shape [steps, users, 3]")
    steps, users, _ = tracks.shape
    if chunk_size is None:
        chunk_size = steps
    txs = scene.transmitters.values()
    arrays = [tx.array if tx.array is not None else scene.tx_array for tx in txs]
    if not arrays or any(a is None for a in arrays):
        raise ValueError("At least one transmitter and an array for each transmitter are required")
    num_tx = len(arrays)
    if demand_bps is not None and (
        not isinstance(demand_bps, torch.Tensor) or demand_bps.shape != (steps, users)
    ):
        raise ValueError("demand_bps must have shape [steps, users]")
    if powers_dbm is not None:
        if not torch.is_tensor(powers_dbm):
            powers_dbm = torch.as_tensor(powers_dbm)
        if powers_dbm.shape not in ((num_tx,), (steps, num_tx)):
            raise ValueError("powers_dbm must have shape [tx] or [steps, tx]")
    varying = powers_dbm is not None and powers_dbm.ndim == 2
    fixed = None if varying else _powers(scene, powers_dbm, 1, num_tx)
    noise, bandwidth = scene.thermal_noise_power, scene.bandwidth
    state = _policy(users, scene.device, noise, bandwidth, hysteresis_db, trigger_steps, min_rss_dbm)
    batches = []
    for array, sites, rows, beams in transmitter_batches(scene, arrays, precoding_vec, tx_batch_size, False):
        origins = torch.stack([tx.position.to(device=scene.device, dtype=scene.dtype) for tx in sites])
        batches.append((array, sites, rows, beams, origins))

    for start in range(0, steps, chunk_size):
        block = slice(start, start + chunk_size)
        points = _real(scene, tracks[block], "positions")
        if not torch.isfinite(points).all():
            raise ValueError("positions must be finite")
        demand = _demand(points, demand_bps[block]) if demand_bps is not None else None
        watts = _powers(scene, powers_dbm[block], len(points), num_tx) if varying else fixed
        yield _simulate_block(scene, batches, points, watts.expand(len(points), 1, -1),
                              state, num_tx, noise, bandwidth, demand, point_batch_size, start)


def _simulate_block(scene, batches, tracks, watts, state, num_tx, noise, bandwidth, demand,
                    point_batch_size, start):
    # advance replaces the serving tensor, preserving this snapshot for the first step.
    previous = state.serving
    users = tracks.shape[1]
    history = previous.new_empty((len(tracks), users))
    signals = tracks.new_empty(history.shape)
    others = torch.empty_like(signals)
    for t, points in enumerate(tracks):
        summary = CoverageAccumulator(users, dtype=tracks.dtype, device=tracks.device)
        current = points.new_zeros(users)
        excluding_current = points.new_zeros(users)
        for array, sites, rows, beams, origins in batches:
            powers = watts[t, 0].index_select(0, rows)[:, None]
            for tile, gain in _los_tiles(scene, array, sites, origins, points, beams, point_batch_size):
                rss = gain * powers
                if start + t > 0:
                    incumbent = rows[:, None] == state.serving[tile]
                    current[tile] += rss.masked_fill(~incumbent, 0.).sum(0)
                    excluding_current[tile] += rss.masked_fill(incumbent, 0.).sum(0)
                summary.add_ordered_tile(rss, rows, tile)

        winner, best, other, _ = summary.finish(noise)
        serving = state.advance(best, winner.long(), current)
        # During a delayed handover the strongest TX is an interferer.
        held = (serving >= 0) & (serving != winner)
        history[t] = serving
        signals[t] = torch.where(held, current, best).masked_fill(serving < 0, 0.)
        others[t] = torch.where(serving < 0, best + other, torch.where(held, excluding_current, other))
    return _metrics(history, signals, others, num_tx, noise, bandwidth, demand, previous)

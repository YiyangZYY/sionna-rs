"""Stream Sionna RT 2.2.1 direct-link RSS into the SYS handover policy."""

import math

import torch

from ...sys.mobility import _metrics, _policy
from ..radio_map_solvers.coverage import CoverageAccumulator
from ..radio_map_solvers.radio_map_solver import _los_tiles
from ..radio_map_solvers.trajectory import _powers, _real
from ..radio_map_solvers.transmitter_batches import transmitter_batches


@torch.no_grad()
def simulate_tracks(
    scene, positions, *, powers_dbm=None, precoding_vec=None,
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
    tracks = _real(scene, positions, "positions")
    if tracks.ndim != 3 or tracks.shape[-1] != 3 or not tracks.numel() or not torch.isfinite(tracks).all():
        raise ValueError("positions must have finite, nonempty shape [steps, users, 3]")
    steps, users, _ = tracks.shape
    txs = scene.transmitters.values()
    arrays = [tx.array if tx.array is not None else scene.tx_array for tx in txs]
    if not arrays or any(a is None for a in arrays):
        raise ValueError("At least one transmitter and an array for each transmitter are required")
    watts = _powers(scene, powers_dbm, steps, len(arrays)).expand(steps, 1, -1)
    noise = scene.thermal_noise_power
    state, demand = _policy(tracks, noise, scene.bandwidth, hysteresis_db, trigger_steps,
                            min_rss_dbm, demand_bps)
    batches = []
    for array, sites, rows, beams in transmitter_batches(scene, arrays, precoding_vec, tx_batch_size, False):
        origins = torch.stack([tx.position.to(tracks) for tx in sites])
        batches.append((array, sites, rows, beams, origins))

    history, signals, others = [], [], []
    for t, points in enumerate(tracks):
        summary = CoverageAccumulator(users, dtype=tracks.dtype, device=tracks.device)
        current = points.new_zeros(users)
        excluding_current = points.new_zeros(users)
        for array, sites, rows, beams, origins in batches:
            powers = watts[t, 0].index_select(0, rows)[:, None]
            for tile, gain in _los_tiles(scene, array, sites, origins, points, beams, point_batch_size):
                rss = gain * powers
                if t:
                    incumbent = rows[:, None] == state.serving[tile]
                    current[tile] += rss.masked_fill(~incumbent, 0.).sum(0)
                    excluding_current[tile] += rss.masked_fill(incumbent, 0.).sum(0)
                summary.add_ordered_tile(rss, rows, tile)

        winner, best, other, _ = summary.finish(noise)
        serving = state.advance(best, winner.long(), current)
        # During a delayed handover the strongest TX is an interferer.
        held = (serving >= 0) & (serving != winner)
        history.append(serving)
        signals.append(torch.where(held, current, best).masked_fill(serving < 0, 0.))
        others.append(torch.where(serving < 0, best + other, torch.where(held, excluding_current, other)))
    return _metrics(torch.stack(history), torch.stack(signals), torch.stack(others),
                    len(arrays), noise, scene.bandwidth, demand)

"""Downlink mobility with hysteresis, time-to-trigger and cell load.

Extends the power and interference definitions in Sionna 2.2.1's
`sionna/rt/radio_map_solvers/radio_map.py` and `sionna/sys/metrics.py`.
The handover and equal-airtime policies here are simulation choices.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class MobilityResult:
    """Per-user histories [steps, users] and per-site histories [steps, TX].

    Serving indices use -1 for outage. RSS and interference are watts, SINR
    is linear, and airtime is a fraction of one step. The site metrics are
    user_count (attached users) and load (total airtime actually consumed).
    """

    serving: Tensor
    handover: Tensor
    rss: Tensor
    interference: Tensor
    sinr: Tensor
    airtime: Tensor
    rate_bps: Tensor
    user_count: Tensor
    load: Tensor


class _Association:
    """Shared policy for dense and tiled power inputs, with one state per user."""

    def __init__(self, users, device, threshold, margin, trigger):
        self.threshold = threshold
        self.margin = margin
        self.trigger = trigger
        self.serving = torch.full((users,), -1, dtype=torch.long, device=device)
        self.candidate = torch.full_like(self.serving, -1)
        self.streak = torch.zeros_like(self.serving)

    def advance(self, best, winner, current):
        previous = self.serving
        covered = (best > 0) & (best >= self.threshold)
        strongest = torch.where(covered, winner, -1)
        attached = (previous >= 0) & (current > 0) & (current >= self.threshold)
        better = attached & (winner != previous) & (best > current * self.margin)
        self.streak = torch.where(better, torch.where(self.candidate == winner, self.streak + 1, 1), 0)
        switch = self.streak >= self.trigger
        self.candidate = torch.where(better & ~switch, winner, -1)
        self.serving = torch.where(attached & ~switch, previous, strongest)
        return self.serving


def _policy(users, device, noise_power_w, bandwidth_hz, hysteresis_db, trigger_steps, min_rss_dbm):
    if type(trigger_steps) is not int or trigger_steps < 1:
        raise ValueError("trigger_steps must be a positive integer")
    for name, value in (("noise_power_w", noise_power_w), ("bandwidth_hz", bandwidth_hz)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not math.isfinite(hysteresis_db) or hysteresis_db < 0:
        raise ValueError("hysteresis_db must be finite and nonnegative")
    if not math.isfinite(min_rss_dbm) and min_rss_dbm != -math.inf:
        raise ValueError("min_rss_dbm must be finite or -inf")
    try:
        threshold = 10. ** ((min_rss_dbm - 30.) / 10.)
        margin = 10. ** (hysteresis_db / 10.)
    except OverflowError as exc:
        raise ValueError("RSS threshold or hysteresis exceeds the power range") from exc
    return _Association(users, device, threshold, margin, trigger_steps)


def _demand(samples, demand_bps):
    if demand_bps is not None:
        if not isinstance(demand_bps, Tensor) or demand_bps.shape != samples.shape[:2]:
            raise ValueError("demand_bps must have shape [steps, users]")
        if demand_bps.is_complex() or demand_bps.dtype == torch.bool:
            raise ValueError("demand_bps must be real")
        demand_bps = demand_bps.to(samples)
        if not (torch.isfinite(demand_bps) & (demand_bps >= 0)).all():
            raise ValueError("demand_bps must be finite and nonnegative")

    return demand_bps


def _metrics(serving, signal, other, num_tx, noise_power_w, bandwidth_hz, demand_bps, previous=None):
    connected = serving >= 0
    handover = torch.zeros_like(connected)
    handover[1:] = connected[1:] & connected[:-1] & (serving[1:] != serving[:-1])
    if previous is not None:
        handover[0] = connected[0] & (previous >= 0) & (serving[0] != previous)

    row = serving.clamp_min(0)
    sinr = signal / (other + noise_power_w)

    counts = serving.new_zeros((len(serving), num_tx))
    users = counts.scatter_add(1, row, connected.long())
    active = connected if demand_bps is None else connected & (demand_bps > 0)
    contenders = counts.scatter_add(1, row, active.long())
    share = active.to(signal.dtype) / contenders.gather(1, row).clamp_min(1)
    capacity = bandwidth_hz * torch.log1p(sinr) / math.log(2.)
    if demand_bps is not None:
        required = demand_bps / capacity.masked_fill(capacity == 0., 1.)
        share = torch.minimum(share, required)
    load = torch.zeros_like(users, dtype=signal.dtype).scatter_add(1, row, share)
    return MobilityResult(serving, handover, signal, other, sinr, share, share * capacity, users, load)


def simulate_mobility(
    rss: Tensor, *, noise_power_w: float, bandwidth_hz: float,
    hysteresis_db: float = 0., trigger_steps: int = 1,
    min_rss_dbm: float = -math.inf, demand_bps: Tensor | None = None,
) -> MobilityResult:
    """Simulate association, co-channel interference and traffic at uniform steps.

    Supply finite nonnegative power in watts [steps, users, TX], for example
    from rt.trajectory_rss. Rows must keep the same user and TX order. A
    challenger must beat the incumbent by more than hysteresis_db for
    trigger_steps consecutive samples. A lost incumbent triggers immediate
    reselection. Attachments after an outage do not count as handovers.

    Each non-muted site contributes interference regardless of its traffic.
    Active attached users split airtime equally. Optional demand_bps [steps,
    users] caps the ideal Shannon rate. Unused shares stay idle. With no
    demand input every attached user has a full buffer.
    """
    if not isinstance(rss, Tensor) or rss.ndim != 3 or not all(rss.shape):
        raise ValueError("rss must have nonempty shape [steps, users, TX]")
    if rss.dtype not in (torch.float32, torch.float64) or not (torch.isfinite(rss) & (rss >= 0)).all():
        raise ValueError("rss must contain finite nonnegative float32 or float64 watts")
    state = _policy(rss.shape[1], rss.device, noise_power_w, bandwidth_hz, hysteresis_db,
                    trigger_steps, min_rss_dbm)
    demand = _demand(rss, demand_bps)
    best, winner = rss.max(-1)
    history = []
    for t in range(len(rss)):
        current = rss[t].gather(1, state.serving.clamp_min(0)[:, None]).squeeze(1)
        history.append(state.advance(best[t], winner[t], current))
    serving = torch.stack(history)
    connected = serving >= 0
    # Mask before summing so a dominant serving site cannot cancel weak signals.
    row = serving.clamp_min(0)
    signal = rss.gather(-1, row[..., None]).squeeze(-1).masked_fill(~connected, 0.)
    sites = torch.arange(rss.shape[-1], device=rss.device)
    other = rss.masked_fill(sites == serving[..., None], 0.).sum(-1)
    return _metrics(serving, signal, other, rss.shape[-1], noise_power_w, bandwidth_hz, demand)

"""Time selective power changes and tiled mobility on one street, CPU or GPU."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

import sionna_rs.rt as rt
from sionna_rs.sys import simulate_mobility


def measure(fn, repeats, cuda, *, before=None):
    timings = []
    peak = 0
    for _ in range(repeats):
        if before is not None:
            before()
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
        start = perf_counter()
        result = fn()
        if cuda:
            torch.cuda.synchronize()
            peak = max(peak, torch.cuda.max_memory_allocated() - baseline)
        timings.append((perf_counter() - start) * 1000)
        if len(timings) != repeats:
            del result
    return result, {"median_ms": median(timings), "peak_MiB": peak / 2**20 if cuda else None}


@torch.no_grad()
def run(args):
    cuda = args.device == "cuda"
    net = rt.Network.from_scene(rt.scenes.simple_street_canyon, device=args.device)
    net.scene.frequency = 3.5e9
    net.scene.tx_array = rt.PlanarArray(1, 4, device=args.device)
    gen = torch.Generator().manual_seed(42)
    sites = torch.rand(args.sites, 3, generator=gen)
    net.add_sites(sites * torch.tensor([116., 14., 8.]) + torch.tensor([-58., -7., 6.]), power_dbm=30.)
    xy = torch.rand(args.users, 2, generator=gen) * torch.tensor([104., 14.]) - torch.tensor([52., 7.])
    users = torch.cat([xy, torch.full((args.users, 1), 1.5)], dim=-1)
    tracks = torch.stack([users, users + torch.tensor([2., 0., 0.])]).to(args.device)
    options = dict(size=[128., 128.], center=[0., 0., 1.5], cell_size=[1., 1.],
                   tx_batch_size=128, cell_batch_size=4096)
    changed = {"site0": -torch.inf, "site1": 36.}
    results = dict(vars(args), torch=torch.__version__, steps=len(tracks))
    if cuda:
        results["gpu"] = torch.cuda.get_device_name()

    net.coverage(**options)
    sweep, results["prepare"] = measure(lambda: net.prepare(list(changed), **options), 1, cuda)
    results["cached_gain_bytes"] = sweep.gain_bytes
    with net.scene.temporary_transmitters(list(changed), powers_dbm=list(changed.values())):
        fresh, results["retrace"] = measure(lambda: net.coverage(**options), args.repeats, cuda)
    sweep.solve(changed)
    replay, results["replay"] = measure(lambda: sweep.solve(changed), args.repeats, cuda)
    for field in ("cell_ind", "rss", "interference", "sinr"):
        torch.testing.assert_close(getattr(fresh, field), getattr(replay, field), atol=1e-14, rtol=2e-5)

    # Change geometry and bearing on only one of the two adjustable sites.
    trial = dict(positions={"site1": [15., 1., 10.]}, azimuth_deg={"site1": 45.})
    with net.scene.temporary_transmitters():
        net.sites["site1"].update(position=[15., 1., 10.], azimuth_deg=45.)
        fresh, results["move_all"] = measure(lambda: net.coverage(**options), args.repeats, cuda)
    sweep.solve(**trial)
    moved, results["move_one"] = measure(lambda: sweep.solve(**trial), args.repeats, cuda,
                                         before=sweep.clear_edit_cache)
    repeated, results["repeat_move"] = measure(lambda: sweep.solve(**trial), args.repeats, cuda)
    results["edit_cache_bytes"] = sweep.edit_cache_bytes
    for result in (moved, repeated):
        for field in ("cell_ind", "rss", "interference", "sinr", "tx_positions"):
            torch.testing.assert_close(getattr(fresh, field), getattr(result, field), atol=1e-14, rtol=2e-5)

    def simulate():
        return net.simulate(tracks, trigger_steps=2)

    simulated, results["mobility"] = measure(simulate, args.repeats, cuda)
    assert torch.equal(simulated.user_count.sum(1), (simulated.serving >= 0).sum(1))
    results["attached"] = simulated.user_count.sum(1).tolist()
    # Dense verification for a bounded set of users, including all TXs.
    # Rates and load depend on the other users and are tested separately.
    sample = tracks[:, :32]
    rss = rt.trajectory_rss(net.scene, sample, tx_batch_size=128)
    reference = simulate_mobility(rss, noise_power_w=net.scene.thermal_noise_power,
                                  bandwidth_hz=net.scene.bandwidth, trigger_steps=2)
    for field in ("serving", "handover", "rss", "interference", "sinr"):
        torch.testing.assert_close(getattr(simulated, field)[:, :32], getattr(reference, field),
                                   atol=1e-14, rtol=2e-5)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--sites", type=int, default=64)
    parser.add_argument("--users", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.sites < 2 or min(args.users, args.repeats) < 1:
        parser.error("Use at least two sites, one user and one repeat")
    print(json.dumps(run(args), indent=2))

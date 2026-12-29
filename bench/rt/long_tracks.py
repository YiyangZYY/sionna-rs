"""Measure time-block mobility and check sampled users against dense RT/SYS."""

import argparse
import json
from time import perf_counter

import torch

import sionna_rs.rt as rt
from sionna_rs.sys import simulate_mobility


@torch.no_grad()
def run(args):
    cuda = args.device == "cuda"
    net = rt.Network.from_scene(rt.scenes.simple_street_canyon, device=args.device)
    net.scene.tx_array = rt.PlanarArray(1, 4, device=args.device)
    gen = torch.Generator().manual_seed(42)
    sites = torch.rand(args.sites, 3, generator=gen)
    net.add_sites(sites * torch.tensor([116., 14., 8.]) + torch.tensor([-58., -7., 6.]), power_dbm=30.)

    # Keep tracks on the host and move all users ten metres along the street.
    tracks = torch.empty(args.steps, args.users, 3)
    xy = torch.rand(args.users, 2, generator=gen)
    tracks[:, :, :2] = xy * torch.tensor([100., 14.]) - torch.tensor([55., 7.])
    tracks[:, :, 0] += torch.linspace(0., 10., args.steps)[:, None]
    tracks[:, :, 2] = 1.5
    net.simulate(tracks[:1], trigger_steps=3)
    count = torch.zeros((), dtype=torch.long, device=args.device)
    attached = count.clone()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
    start = perf_counter()
    for block in net.iter_simulate(tracks, chunk_size=args.chunk_size, trigger_steps=3):
        count += block.handover.sum()
        attached += block.user_count.sum()
        del block
    if cuda:
        torch.cuda.synchronize()
    elapsed = perf_counter() - start
    peak = (torch.cuda.max_memory_allocated() - baseline) / 2**20 if cuda else None
    result = dict(vars(args), seconds=elapsed, peak_MiB=peak, handovers=count.item(),
                  attached_user_steps=attached.item(), torch=torch.__version__)
    if cuda:
        result["gpu"] = torch.cuda.get_device_name()

    # Outside the timed interval, check the same route on a small user subset.
    # Bound the dense reference to 8M link powers, including every time step.
    sample_size = min(32, args.users, 8_000_000 // (args.sites * args.steps))
    if sample_size:
        sample = tracks[:, :sample_size]
        rss = rt.trajectory_rss(net.scene, sample, tx_batch_size=128, point_batch_size=4096)
        reference = simulate_mobility(rss, noise_power_w=net.scene.thermal_noise_power,
                                      bandwidth_hz=net.scene.bandwidth, trigger_steps=3)
        offset = 0
        for block in net.iter_simulate(sample, chunk_size=args.chunk_size, trigger_steps=3):
            end = offset + len(block.serving)
            for key, value in vars(block).items():
                torch.testing.assert_close(value, getattr(reference, key)[offset:end], rtol=2e-5, atol=1e-14)
            offset = end
        assert offset == args.steps
    result["checked_users"] = sample_size
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--sites", type=int, default=16)
    parser.add_argument("--users", type=int, default=128)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=16)
    args = parser.parse_args()
    if min(args.sites, args.users, args.steps, args.chunk_size) < 1:
        parser.error("Counts and block size must be positive")
    print(json.dumps(run(args), indent=2))

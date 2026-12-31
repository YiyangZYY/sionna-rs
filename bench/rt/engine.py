"""Measure moving-TX LoS throughput and verify retained frames with RadioMapSolver.

Use CUDA_VISIBLE_DEVICES for single-process sharding or torchrun --distributed
for one GPU per rank. Inputs live on the primary device before timing starts.
"""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

import sionna_rs.rt as rt


def synchronize(devices):
    for device in devices:
        if device.type == "cuda":
            torch.cuda.synchronize(device)


@torch.no_grad()
def benchmark(args):
    rank = dist.get_rank() if args.distributed else 0
    world = dist.get_world_size() if args.distributed else 1
    device = torch.device("cuda", torch.cuda.current_device()) if args.cuda else torch.device("cpu")
    scene = rt.load_scene(rt.scenes.simple_street_canyon, device=device)
    scene.frequency = 3.5e9
    scene.tx_array = rt.PlanarArray(1, 4, device=device)
    points = torch.rand(args.num_tx, 3, generator=torch.Generator().manual_seed(42))
    base = points * torch.tensor([116., 14., 8.]) + torch.tensor([-58., -7., 6.])
    scene.set_transmitters(base, powers_dbm=30.)
    positions = base.to(device).expand(args.frames, -1, -1).clone()
    positions[:, :, 0] += torch.arange(args.frames, device=device)[:, None] * .03125
    grid = dict(center=[0., 0., 1.5], size=[128., 128.], cell_size=[1., 1.],
                tx_batch_size=128, precoding_vec=torch.full((4,), .5, device=device))
    devices = None if args.distributed or not args.cuda else "auto"
    synchronize([device])
    start = perf_counter()
    with rt.Engine(scene, **grid, devices=devices, distributed=args.distributed,
                   cell_batch_size=16384, cuda_graph=not args.eager) as engine:
        synchronize(engine.devices)
        setup = perf_counter() - start
        for _ in range(3):
            engine.solve()
        if args.distributed:
            dist.barrier()
        synchronize(engine.devices)
        start = perf_counter()
        outputs = list(engine.simulate(positions))
        synchronize(engine.devices)
        elapsed = perf_counter() - start
        count = len(engine.devices) * world

    # Hold results across graph replays and close() to catch output aliasing.
    checks = range(args.frames) if args.verify_all else sorted({0, args.frames // 2, args.frames - 1})
    assert len(outputs) == args.frames
    for i in checks:
        if args.verify_all and i % world != rank:
            continue
        scene.update_transmitters(positions=positions[i])
        ref = rt.RadioMapSolver()(scene, **grid, max_depth=0, cell_batch_size=4096, output="coverage")
        for name in ("tx_positions", "cell_ind", "rss", "interference", "sinr"):
            actual, expected = getattr(outputs[i], name), getattr(ref, name)
            torch.testing.assert_close(actual, expected, rtol=2e-5 if actual.is_floating_point() else 0, atol=1e-14)
    if args.distributed:
        times = torch.tensor([setup, elapsed], dtype=torch.float64, device=device)
        dist.all_reduce(times, op=dist.ReduceOp.MAX)
        setup, elapsed = times.tolist()
    return dict(torch=torch.__version__, devices=count, distributed=args.distributed, num_tx=args.num_tx,
                cuda_graph=args.cuda and not args.eager, frames=args.frames, verified=len(checks),
                setup_s=setup, seconds=elapsed, maps_s=args.frames / elapsed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--verify-all", action="store_true")
    parser.add_argument("--frames", type=int, default=64)
    parser.add_argument("--num-tx", type=int, default=10000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.frames, args.num_tx) <= 0:
        parser.error("--frames and --num-tx must be positive")
    if args.distributed:
        if args.cuda:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl" if args.cuda else "gloo", timeout=timedelta(seconds=180))
    try:
        result = benchmark(args)
        if not args.distributed or dist.get_rank() == 0:
            report = json.dumps(result, indent=2)
            print(report)
            if args.output:
                args.output.write_text(report + "\n")
    finally:
        if args.distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

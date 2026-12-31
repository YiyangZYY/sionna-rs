"""Compare TX sharding with concurrent and batched moving-TX requests.

Use CUDA_VISIBLE_DEVICES to select GPUs. Includes input staging, queue time,
device work and delivery of a ready CoverageMap. Checks run outside timing.
"""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from queue import SimpleQueue
from time import perf_counter

import torch

import sionna_rs.rt as rt


def _run(pool, frames, concurrency, names):
    done = SimpleQueue()
    outputs = [None] * len(frames)
    latencies = []
    sent = 0
    t0 = perf_counter()
    for received in range(len(frames)):
        while sent < min(received + concurrency, len(frames)):
            started = perf_counter()
            future = pool.submit(frames[sent], profile=names[sent])
            future.add_done_callback(
                lambda f, i=sent, start=started: done.put((i, f, perf_counter() - start))
            )
            sent += 1
        i, ready, seconds = done.get(timeout=120)
        outputs[i] = ready.result()
        latencies.append(seconds * 1000)
    elapsed = perf_counter() - t0
    latencies.sort()
    return outputs, dict(maps_s=len(frames) / elapsed, seconds=elapsed,
                         p50_ms=latencies[math.ceil(.50 * len(frames)) - 1],
                         p95_ms=latencies[math.ceil(.95 * len(frames)) - 1])


@torch.no_grad()
def benchmark(args):
    scene = rt.load_scene(rt.scenes.simple_street_canyon, device="cuda:0" if args.cuda else "cpu")
    scene.tx_array = rt.PlanarArray(1, 4, device=scene.device)
    scene.frequency = 3.5e9
    points = torch.rand(args.num_tx, 3, generator=torch.Generator().manual_seed(42))
    base = points * torch.tensor([116., 14., 8.]) + torch.tensor([-58., -7., 6.])
    scene.set_transmitters(base, powers_dbm=30.)
    frames = base.expand(args.frames, -1, -1).clone()
    frames[:, :, 0] += torch.arange(args.frames)[:, None] * .03125
    grid = dict(center=[0., 0., 1.5], size=[128., 128.], cell_size=[128. / args.side] * 2,
                tx_batch_size=128, cell_batch_size=min(16384, args.side ** 2))
    profiles = {}
    names = ["default"] * len(frames)
    if args.profiles:
        for material in scene.radio_materials.values():
            material.scattering_coefficient = .35
        profiles = dict(coarse=dict(cell_size=[256. / args.side] * 2),
                        mixed=dict(max_depth=2, samples_per_tx=256, transmission=True, diffuse_reflection=True))
        pattern = ("mixed", "default", "coarse", "default", "default", "coarse", "default", "default")
        names = [pattern[i % len(pattern)] for i in range(len(frames))]
    count = torch.cuda.device_count() if args.cuda else 1
    if not count:
        raise RuntimeError("--cuda requires visible GPUs")
    devices = list(range(count)) if args.cuda else None
    report = dict(torch=torch.__version__, devices=count, frames=args.frames, side=args.side,
                  num_tx=args.num_tx, concurrency=args.concurrency, shared=args.shared, runs=[])
    references = {}
    configs = [(None, args.batch_size)] if args.tune else [(count, 1), (1, 1), (1, args.batch_size)]
    if profiles:
        configs = [(args.devices_per_worker, args.batch_size)]
        report["profiles"] = profiles
    report["adaptive"] = args.adaptive
    for width, batch in dict.fromkeys(configs):
        start = perf_counter()
        options = dict(**grid, devices=devices, max_batch_size=batch, max_pending=args.concurrency,
                       profiles=profiles, adaptive=args.adaptive)
        if args.tune:
            pool = rt.EnginePool.tune(scene, **options, concurrency=args.concurrency)
        else:
            pool = rt.EnginePool(scene, **options, devices_per_worker=width)
        with pool:
            if args.tune:
                report["tuning"] = [asdict(row) for row in pool.tuning]
                width, batch = len(pool.groups[0]), pool.max_batch_size
            _run(pool, frames[:min(len(frames), 2 * count * batch)], args.concurrency, names)
            setup = perf_counter() - start
            before, batches = pool.completed, pool.batches
            initial = pool.stats
            outputs, stats = _run(pool, frames, args.concurrency, names)
            if profiles or args.adaptive:
                stats["groups"] = {}
                for key, groups in pool.stats.items():
                    rows = []
                    for h, warm in zip(groups, initial[key], strict=True):
                        rows.append(dict(completed=h.completed - warm.completed, batches=h.batches - warm.batches,
                                         single_ms=h.single_ms, batch_ms=h.batch_ms))
                    stats["groups"][key] = rows
            completed = [a - b for a, b in zip(pool.completed, before, strict=True)]
            dispatches = [a - b for a, b in zip(pool.batches, batches, strict=True)]
        assert sum(completed) == len(frames)
        checks = range(args.frames) if args.verify_all else sorted({0, args.frames // 2, args.frames - 1})
        for i in checks:
            if i not in references:
                with scene.temporary_transmitters(positions=frames[i]):
                    settings = grid | profiles.get(names[i], {})
                    if settings.get("max_depth"):
                        settings.update(reflection_model="jones", refraction=True)
                    references[i] = rt.Network(scene).coverage(**settings)
            for name in ("cell_ind", "rss", "interference", "sinr", "tx_positions"):
                expected = getattr(references[i], name).cpu()
                actual = getattr(outputs[i], name).cpu()
                torch.testing.assert_close(actual, expected, rtol=2e-5 if actual.is_floating_point() else 0,
                                           atol=1e-14 if actual.is_floating_point() else 0)
        del outputs
        stats.update(devices_per_worker=width, max_batch_size=batch, setup_s=setup, verified=len(checks),
                     completed=completed, dispatches=dispatches)
        report["runs"].append(stats)
        print(json.dumps(stats), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--adaptive", action="store_true", help="Use runtime service times")
    parser.add_argument("--profiles", action="store_true", help="Interleave two grids and sampled Jones paths")
    parser.add_argument("--devices-per-worker", type=int, help="Group width for --profiles")
    parser.add_argument("--tune", action="store_true", help="Calibrate first, then time the selected configuration")
    parser.add_argument("--shared", action="store_true", help="Record that other jobs share the GPUs")
    parser.add_argument("--verify-all", action="store_true")
    parser.add_argument("--num-tx", type=int, default=64)
    parser.add_argument("--frames", type=int, default=128)
    parser.add_argument("--side", type=int, default=64)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.profiles and args.tune:
        parser.error("--tune requires a single profile")
    if args.devices_per_worker is not None and not args.profiles:
        parser.error("--devices-per-worker requires --profiles")
    if args.devices_per_worker is None:
        args.devices_per_worker = 1
    if min(args.frames, args.num_tx, args.side, args.concurrency, args.batch_size) <= 0:
        parser.error("Workload dimensions must be positive")
    report = benchmark(args)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

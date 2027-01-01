"""Exercise sampled coverage under changing concurrency with bounded result retention.

Use --baseline for one frame per worker. Reference solves and per-window
checks are outside the timer. The same eight moving poses repeat throughout.
"""

import argparse
import json
from pathlib import Path
import sys

import torch

import sionna_rs.rt as rt
from engine_pool import _run


def _workload(args, device):
    scene = rt.load_scene(rt.scenes.simple_street_canyon, device=device)
    scene.tx_array = rt.PlanarArray(1, 4, device=device)
    for material in scene.radio_materials.values():
        material.scattering_coefficient = .35
    points = torch.rand(args.num_tx, 3, generator=torch.Generator().manual_seed(42))
    base = points * torch.tensor([116., 14., 8.]) + torch.tensor([-58., -7., 6.])
    scene.set_transmitters(base, powers_dbm=30.)
    poses = [base + torch.tensor([i / 32., 0., 0.]) for i in range(8)]
    grid = dict(center=[0., 0., 1.5], size=[128., 128.], cell_size=[2., 2.],
                tx_batch_size=args.tx_batch_size, samples_per_tx=args.samples, max_depth=2,
                diffuse_reflection=True, transmission=True)
    refs = []
    for pos in poses:
        with scene.temporary_transmitters(positions=pos):
            ref = rt.Network(scene).coverage(**grid, reflection_model="jones", refraction=True)
            refs.append({k: getattr(ref, k).cpu() for k in ("cell_ind", "rss", "interference", "sinr", "tx_positions")})
    return scene, grid, poses, refs


def _memory(devices):
    return [dict(device=d, allocated=torch.cuda.memory_allocated(d), reserved=torch.cuda.memory_reserved(d),
                 peak=torch.cuda.max_memory_allocated(d), free=torch.cuda.mem_get_info(d)[0]) for d in devices]


@torch.no_grad()
def benchmark(args):
    devices = list(range(torch.cuda.device_count())) if args.cuda else []
    if args.cuda and not devices:
        raise RuntimeError("--cuda needs visible GPUs")
    scene, grid, poses, refs = _workload(args, "cuda:0" if devices else "cpu")
    frames = [poses[i % len(poses)] for i in range(args.frames)]
    names = ["default"] * len(frames)
    report = dict(torch=torch.__version__, devices=devices, shared=args.shared, continuous=not args.baseline,
                  num_tx=args.num_tx, grid=grid, batch_size=args.batch_size, width=args.devices_per_worker,
                  windows=[])
    with rt.EnginePool(scene, **grid, devices=devices or None, devices_per_worker=args.devices_per_worker,
                       continuous=not args.baseline, max_batch_size=args.batch_size,
                       max_pending=max(args.concurrency)) as pool:
        _run(pool, frames, max(args.concurrency), names)
        report["warm_memory"] = _memory(devices)
        for window in range(args.windows):
            concurrency = args.concurrency[window % len(args.concurrency)]
            for device in devices:
                torch.cuda.reset_peak_memory_stats(device)
            before = pool.stats["default"]
            outputs, row = _run(pool, frames, concurrency, names)
            after = pool.stats["default"]
            for i, result in enumerate(outputs):
                for name, expected in refs[i % len(refs)].items():
                    value = getattr(result, name).cpu()
                    torch.testing.assert_close(value, expected, atol=1e-14, rtol=2e-5 if value.is_floating_point() else 0)
            del outputs, result
            for key in ("completed", "batches", "steps", "frame_steps", "limited_steps", "oom_retries"):
                row[key] = [getattr(b, key) - getattr(a, key) for a, b in zip(before, after, strict=True)]
            assert sum(row["completed"]) == args.frames
            if sys.platform == "linux" and Path("/proc/self/status").exists():
                status = Path("/proc/self/status").read_text().splitlines()
                row["host_rss"] = next(int(line.split()[1]) * 1024 for line in status if line.startswith("VmRSS:"))
            row.update(window=window, concurrency=concurrency, verified=args.frames, memory=_memory(devices))
            report["windows"].append(row)
            print(json.dumps(row), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--devices-per-worker", type=int, default=1)
    parser.add_argument("--num-tx", type=int, default=16)
    parser.add_argument("--tx-batch-size", type=int, default=8)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--frames", type=int, default=32)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[2, 16])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.num_tx, args.tx_batch_size, args.samples, args.windows, args.frames,
           args.batch_size, args.devices_per_worker, *args.concurrency) < 1:
        parser.error("All workload sizes must be positive")
    report = benchmark(args)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

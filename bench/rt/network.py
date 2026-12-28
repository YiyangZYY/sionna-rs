"""Compare full and streaming LoS coverage on the same street and grid.

Use torchrun with --distributed to split only the streaming solve by TX.
Use --reference-rows to check large single-device grids in horizontal strips.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
from statistics import median
from time import perf_counter

import torch
import torch.distributed as dist

import sionna_rs
import sionna_rs.rt as rt


def _dense_metrics(result, noise):
    rss = result.rss
    best, row = rss.max(0)
    rss.scatter_(0, row[None], 0.)
    other = rss.sum(0)
    return torch.where(best > 0, row, -1).int(), best, other, best / (other + noise)


def _strip_metrics(solver, scene, side, rows, **options):
    """Keep all sites per strip, then concatenate only four cell metrics."""
    # Binary-exact spacing keeps each center identical to the original grid.
    if side <= 0 or side & (side - 1) or not 1 <= rows <= side:
        raise ValueError("strip checks need a power-of-two side and 1 <= rows <= side")
    step = 128 / side
    parts = []
    for start in range(0, side, rows):
        height = min(rows, side - start)
        y = (start + height / 2) * step - 64.
        result = solver(scene, center=[0., y, 1.5], size=[128., height * step],
                        cell_size=[step, step], output="full", **options)
        parts.append(_dense_metrics(result, scene.thermal_noise_power))
        del result
    return tuple(torch.cat(column, dim=0) for column in zip(*parts, strict=True))


def _revision():
    root = Path(__file__).resolve().parents[2]
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=root)
        return sha + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


@torch.no_grad()
def benchmark(args):
    cuda = args.device == "cuda"
    device = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
    scene = rt.load_scene(rt.scenes.simple_street_canyon, device=device)
    scene.frequency = 3.5e9
    scene.tx_array = rt.PlanarArray(1, 4, device=device)
    bvh = scene.bvh
    points = torch.rand(args.num_tx, 3, generator=torch.Generator().manual_seed(args.seed))
    positions = points * torch.tensor([116., 14., 8.]) + torch.tensor([-58., -7., 6.])
    if cuda:
        torch.cuda.synchronize()
    setup = perf_counter()
    scene.set_transmitters(positions, powers_dbm=30.)
    if cuda:
        torch.cuda.synchronize()
    setup_ms = 1e3 * (perf_counter() - setup)
    weights = torch.full((4,), 0.5, device=device)
    solver = rt.RadioMapSolver()

    options = dict(max_depth=0, precoding_vec=weights, tx_batch_size=args.batch_size,
                   cell_batch_size=args.cell_batch_size)

    def run(mode):
        if mode == "strips":
            return _strip_metrics(solver, scene, args.side, args.reference_rows, **options)
        result = solver(
            scene, center=[0., 0., 1.5], size=[128., 128.], cell_size=[128 / args.side] * 2,
            output=mode, distributed=args.distributed and mode == "coverage", **options,
        )
        if mode == "full":
            return _dense_metrics(result, scene.thermal_noise_power)
        return result.cell_ind, result.rss, result.interference, result.sinr

    report = dict(vars(args), torch=torch.__version__, threads=torch.get_num_threads(),
                  version=sionna_rs.__version__, revision=_revision(), dtype=str(scene.dtype),
                  setup_ms=setup_ms, full_layer_bytes=4 * args.side**2 * args.num_tx,
                  ranks=dist.get_world_size() if args.distributed else 1, samples=[])
    if cuda:
        report["gpu"] = torch.cuda.get_device_name()
        report["cuda"] = torch.version.cuda
        report["device_bytes"] = torch.cuda.mem_get_info()[1]
    with scene.temporary_transmitters("tx0", powers_dbm=-torch.inf):
        trial = run("coverage")
        assert not (trial[0] == 0).any()
        del trial
    assert scene.get("tx0").power_dbm == 30.

    for mode in ("strips" if args.reference_rows else "full", "coverage"):
        if cuda:
            torch.cuda.empty_cache()
        values = tuple(value.cpu() for value in run(mode))
        if mode != "coverage":
            reference = values
            report["covered_cells"] = int((reference[0] >= 0).sum())
            assert report["covered_cells"] > 0
        else:
            torch.testing.assert_close(values[0], reference[0], rtol=0, atol=0)
            torch.testing.assert_close(values[1:], reference[1:], rtol=2e-5, atol=1e-14)
            report["max_abs_error"] = {
                name: float((value - ref).abs().max())
                for name, value, ref in zip(("rss", "interference", "sinr"), values[1:], reference[1:], strict=True)
            }
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
        times = []
        for _ in range(args.repeats):
            if args.distributed:
                dist.barrier()
            start = perf_counter()
            outputs = run(mode)
            if cuda:
                torch.cuda.synchronize()
            times.append(1e3 * (perf_counter() - start))
            del outputs
        peak = torch.cuda.max_memory_allocated() - baseline if cuda else None
        if args.distributed:
            # Report wall time of the slowest rank and the largest per-device peak.
            stats = torch.tensor([*times, peak or 0], dtype=torch.float64, device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.MAX)
            times = stats[:-1].tolist()
            peak = int(stats[-1]) if cuda else None
        used = report["device_bytes"] - torch.cuda.mem_get_info()[0] if cuda else None
        report["samples"].append(dict(output=mode, peak_bytes=peak, device_used_after_bytes=used,
                                      median_ms=median(times), times_ms=times))
    assert scene.bvh is bvh
    if not args.distributed or dist.get_rank() == 0:
        print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--num-tx", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cell-batch-size", type=int, default=4096)
    parser.add_argument("--side", type=int, default=128)
    parser.add_argument("--reference-rows", type=int,
                        help="full-map rows per reference strip on a power-of-two square grid")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--distributed", action="store_true")
    args = parser.parse_args()
    if min(args.num_tx, args.batch_size, args.cell_batch_size, args.side, args.repeats) <= 0:
        parser.error("sizes and repeats must be positive")
    if args.reference_rows is not None:
        if args.distributed or not 1 <= args.reference_rows <= args.side or args.side & (args.side - 1):
            parser.error("--reference-rows requires a single device, a power-of-two side and 1..side rows")
    if args.distributed:
        if args.device == "cuda":
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl" if args.device == "cuda" else "gloo")
    try:
        benchmark(args)
    finally:
        if args.distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

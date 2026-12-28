"""Compare full and streaming LoS coverage on the same street and grid.

Use torchrun with --distributed to split only the streaming solve by TX.
The full reference must fit on each device for this comparison.
"""

import argparse
import json
import os
from statistics import median
from time import perf_counter

import torch
import torch.distributed as dist

import sionna_rs.rt as rt


def _dense_metrics(result, noise):
    rss = result.rss
    best, row = rss.max(0)
    rss.scatter_(0, row[None], 0.)
    other = rss.sum(0)
    return torch.where(best > 0, row, -1).int(), best, other, best / (other + noise)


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
    scene.set_transmitters(positions, powers_dbm=30.)
    weights = torch.full((4,), 0.5, device=device)
    solver = rt.RadioMapSolver()

    def run(mode):
        result = solver(
            scene, center=[0., 0., 1.5], size=[128., 128.], max_depth=0,
            cell_size=[128 / args.side] * 2, precoding_vec=weights,
            tx_batch_size=args.batch_size, cell_batch_size=args.cell_batch_size,
            output=mode, distributed=args.distributed and mode == "coverage",
        )
        if mode == "full":
            return _dense_metrics(result, scene.thermal_noise_power)
        return result.cell_ind, result.rss, result.interference, result.sinr

    report = dict(vars(args), torch=torch.__version__, threads=torch.get_num_threads(),
                  ranks=dist.get_world_size() if args.distributed else 1, samples=[])
    if cuda:
        report["gpu"] = torch.cuda.get_device_name()
    with scene.temporary_transmitters("tx0", powers_dbm=-torch.inf):
        trial = run("coverage")
        assert not (trial[0] == 0).any()
        del trial
    assert scene.get("tx0").power_dbm == 30.

    for mode in ("full", "coverage"):
        values = tuple(value.cpu() for value in run(mode))
        if mode == "full":
            reference = values
            report["covered_cells"] = int((reference[0] >= 0).sum())
            assert report["covered_cells"] > 0
        else:
            torch.testing.assert_close(values[0], reference[0], rtol=0, atol=0)
            torch.testing.assert_close(values[1:], reference[1:], rtol=2e-5, atol=1e-14)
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
        report["samples"].append(dict(output=mode, peak_bytes=peak,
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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--distributed", action="store_true")
    args = parser.parse_args()
    if min(args.num_tx, args.batch_size, args.cell_batch_size, args.side, args.repeats) <= 0:
        parser.error("sizes and repeats must be positive")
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

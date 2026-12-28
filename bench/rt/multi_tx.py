"""Measure the effect of TX batching on LoS map memory and latency.

Run python bench/rt/multi_tx.py --device cuda for PyTorch peak allocations.
Both runs include the output map and use the same scene and beam weights.
"""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

import sionna_rs.rt as rt


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--num-tx", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--side", type=int, default=128)
    args = parser.parse_args()
    if min(args.num_tx, args.batch_size, args.side) <= 0:
        parser.error("sizes must be positive")
    device = args.device
    cuda = device == "cuda"
    scene = rt.load_scene(rt.scenes.simple_street_canyon, device=device)
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=4, device=device)
    for i in range(args.num_tx):
        x = 120 * ((i + 0.5) / args.num_tx - 0.5)
        scene.add(rt.Transmitter(f"tx{i}", position=[x, (-1)**i * 6., 12.], device=device))
    weights = torch.full((4,), 0.5, device=device)
    solver = rt.RadioMapSolver()

    def run(batch_size):
        return solver(
            scene, center=[0., 0., 1.5], size=[128., 128.], max_depth=0,
            cell_size=[128 / args.side] * 2, precoding_vec=weights, tx_batch_size=batch_size,
        ).path_gain

    reference = run(None).cpu()
    report = dict(vars(args), torch=torch.__version__, samples=[])
    if cuda:
        report["gpu"] = torch.cuda.get_device_name()
    for batch in (None, args.batch_size):
        torch.testing.assert_close(run(batch).cpu(), reference, rtol=1e-4, atol=1e-12)
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
        elapsed = []
        for _ in range(5):
            start = perf_counter()
            gain = run(batch)
            if cuda:
                torch.cuda.synchronize()
            elapsed.append(1e3 * (perf_counter() - start))
            del gain
        peak = torch.cuda.max_memory_allocated() - baseline if cuda else None
        report["samples"].append(dict(tx_batch_size=batch, peak_bytes=peak,
                                      median_ms=median(elapsed), times_ms=elapsed))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

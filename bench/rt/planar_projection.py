"""Time planar projection and accumulation on one GPU against the tensor path."""

import argparse
import json
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch

from sionna_rs._ops.rt import radio_map_solvers as ops
from sionna_rs.rt.radio_map_solvers.angular_specular import _add_cells


def run(count, repeats):
    if not ops.HAS_CUDA_PLANAR_PROJECTION:
        raise RuntimeError("Build the CUDA extension with planar projection first")
    rng = torch.Generator(device="cuda").manual_seed(42)
    origins = torch.rand(count, 3, device="cuda", generator=rng)
    origins[:, :2] = origins[:, :2] * 640 - 320
    origins[:, 2] = origins[:, 2] * 40 + 2
    directions = torch.randn(count, 3, device="cuda", generator=rng)
    directions = torch.nn.functional.normalize(directions, dim=-1)
    stop = torch.rand(count, device="cuda", generator=rng) * 300
    power = torch.rand(count, device="cuda", generator=rng)
    sites = torch.arange(count, device="cuda") % 64
    hit = SimpleNamespace(points=origins, sites=sites)
    grid = SimpleNamespace(to_world=torch.eye(3, device="cuda"), center=origins.new_tensor([0., 0., 1.5]),
                           cell_size=origins.new_tensor([10., 10.]), cells_per_dim=(64, 64))
    layers = [origins.new_zeros(64, 4096) for _ in range(2)]
    times = [[], []]
    for i in range(repeats + 5):
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            layers[j].zero_()
            # No inputs require derivatives. Enabling gradients selects the
            # original tensor implementation without constructing a graph.
            with torch.set_grad_enabled(j == 0):
                torch.cuda.synchronize()
                start = perf_counter()
                _add_cells(grid, layers[j], hit, directions, stop, power, .13, True)
                torch.cuda.synchronize()
                if i >= 5:
                    times[j].append((perf_counter() - start) * 1e6)
    torch.testing.assert_close(layers[1], layers[0], rtol=2e-5, atol=0.)
    return dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(), rays=count,
                occupied=int(layers[0].count_nonzero()), repeats=repeats,
                tensor_us=median(times[0]), native_us=median(times[1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rays", type=int, default=65536)
    parser.add_argument("--repeats", type=int, default=101)
    args = parser.parse_args()
    if min(args.rays, args.repeats) < 1:
        parser.error("Use positive ray and repeat counts")
    print(json.dumps(run(args.rays, args.repeats), indent=2))

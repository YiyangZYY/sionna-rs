"""Compare Lambertian field transfer with the PyTorch slab implementation."""

import argparse
import json
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch

from sionna_rs._ops.rt.lambertian import lambertian_field
from sionna_rs.rt.radio_map_solvers.slab_transport import _diffuse


@torch.no_grad()
def run(n, repeats):
    rng = torch.Generator(device="cuda").manual_seed(42)

    def normal(*shape):
        return torch.randn(*shape, generator=rng, device="cuda")

    incident, outgoing, normals = torch.nn.functional.normalize(normal(3, n, 3), dim=-1)
    field, reflected = normal(2, n, 4, 2)
    scattering = torch.rand(n, device="cuda", generator=rng)
    a, b = torch.nn.functional.normalize(normal(n, 2).abs(), dim=-1).unbind(1)
    xpd = torch.stack([a, -b, b, a], dim=1).reshape(n, 2, 2)
    hit = SimpleNamespace(dirs=incident, normals=normals, field=field, solid_angle=2 * torch.pi)

    def tensor():
        return _diffuse(hit, outgoing, reflected, scattering, xpd)

    def native():
        return lambertian_field(incident, outgoing, normals, field, reflected, scattering, xpd,
                                solid_angle=hit.solid_angle)

    expected, actual = tensor(), native()
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    times = {tensor: [], native: []}
    for i in range(5 + repeats):
        for step in ((tensor, native) if i % 2 == 0 else (native, tensor)):
            torch.cuda.synchronize()
            start = perf_counter()
            step()
            torch.cuda.synchronize()
            if i >= 5:
                times[step].append((perf_counter() - start) * 1e6)
    return dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(), rays=n, repeats=repeats,
                max_error=(expected - actual).abs().max().item(),
                tensor_us=median(times[tensor]), native_us=median(times[native]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rays", type=int, default=65536)
    parser.add_argument("--repeats", type=int, default=101)
    args = parser.parse_args()
    if min(args.rays, args.repeats) < 1:
        parser.error("Use positive ray and repeat counts")
    print(json.dumps(run(args.rays, args.repeats), indent=2))

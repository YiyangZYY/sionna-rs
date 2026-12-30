"""Compare selective and full solves for a two-hit Jones map in a street."""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

import sionna_rs.rt as rt


def measure(function, repeats, cuda, *, before=None):
    times = []
    for _ in range(repeats):
        if before is not None:
            before()
        if cuda:
            torch.cuda.synchronize()
        start = perf_counter()
        result = function()
        if cuda:
            torch.cuda.synchronize()
        times.append(1000 * (perf_counter() - start))
    return result, median(times)


@torch.no_grad()
def run(args):
    net = rt.Network.from_scene(rt.scenes.simple_street_canyon, device=args.device)
    wall = rt.RadioMaterial("wall", thickness=.06, relative_permittivity=4., conductivity=.08,
                            scattering_coefficient=.55, device=args.device)
    for item in net.scene.objects.values():
        item.radio_material = wall
    panel = rt.PlanarArray(1, 2, pattern="tr38901", polarization="VH", device=args.device)
    x = torch.linspace(-42., 42., args.sites)
    net.add_sites(torch.stack([x, torch.zeros_like(x), torch.full_like(x, 8.)], -1),
                  power_dbm=30., arrays=panel)
    options = dict(center=[0., 0., 1.5], size=[96., 40.], cell_size=[2., 2.],
                   samples_per_tx=args.samples, max_depth=2, tx_batch_size=args.batch, seed=42,
                   specular_reflection=True, transmission=True, refraction=True,
                   diffuse_reflection=True, reflection_model="jones")
    cuda = args.device == "cuda"
    position = [-38., 2., 10.]
    net.coverage(**options)
    sweep, preparation = measure(lambda: net.prepare("site0", **options), 1, cuda)
    with net.scene.temporary_transmitters():
        net.sites["site0"].update(position=position, azimuth_deg=10.)
        full, fresh = measure(lambda: net.coverage(**options), args.repeats, cuda)

    def change():
        return sweep.solve(positions={"site0": position}, azimuth_deg={"site0": 10.})

    change()
    partial, selective = measure(change, args.repeats, cuda, before=sweep.clear_edit_cache)
    repeated, cached = measure(change, args.repeats, cuda)
    for result in (partial, repeated):
        for key in ("cell_ind", "tx_positions", "rss", "interference", "sinr"):
            torch.testing.assert_close(getattr(full, key), getattr(result, key), rtol=2e-5, atol=1e-14)
    return dict(vars(args), torch=torch.__version__, prepare_ms=preparation, full_ms=fresh,
                selective_ms=selective, cached_ms=cached, edit_cache_bytes=sweep.edit_cache_bytes,
                cells=full.rss.numel())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--sites", type=int, default=8)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.sites < 2 or min(args.repeats, args.samples, args.batch) < 1:
        parser.error("Supply two or more sites and positive sample, repeat and batch counts")
    print(json.dumps(run(args), indent=2))

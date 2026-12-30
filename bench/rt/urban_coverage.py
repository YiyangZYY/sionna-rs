"""Check streamed mixed propagation against dense layers on Sionna RT's Munich mesh."""

import argparse
import json
import math
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

import sionna_rs.rt as rt
from sionna_rs._ops.rt import lambertian


@torch.no_grad()
def run(args):
    scene = rt.load_scene(str(args.scene), merge_shapes=True, device=args.device)
    scene.frequency = 3.5e9
    for material in scene.radio_materials.values():
        material.scattering_coefficient = .35
    scene.tx_array = rt.PlanarArray(1, 2, pattern="tr38901", polarization="VH", device=args.device)
    # Synthetic roof and mast layout. Place transmitters eight metres above
    # the first surface seen from above, including the ground in open streets.
    side = math.ceil(math.sqrt(args.sites))
    axis = torch.linspace(-300., 300., side, device=args.device)
    points = torch.cartesian_prod(axis, axis)[:args.sites]
    origins = torch.cat([points, points.new_full((len(points), 1), 150.)], 1)
    down = torch.zeros_like(origins)
    down[:, 2] = -1.
    distances, _, ids, _ = scene.trace_closest(origins, down, t_min=1e-3)
    if not (ids[:, 0] >= 0).all():
        raise ValueError("The deployment grid extends beyond the scene ground")
    origins[:, 2] += 8. - distances
    scene.set_transmitters(origins, powers_dbm=30.)
    options = dict(center=[0., 0., 1.5], size=[640., 640.], cell_size=[10., 10.],
                   max_depth=args.depth, samples_per_tx=args.samples, seed=42, refraction=True,
                   reflection_model="jones", transmission=True, diffuse_reflection=True)
    solver = rt.RadioMapSolver()
    cuda = args.device == "cuda"
    native_rays = 0
    native = lambertian.lambertian_field

    def counted(incident, *args, **kwargs):
        nonlocal native_rays
        native_rays += len(incident)
        return native(incident, *args, **kwargs)

    streamed_backend = nullcontext()
    reference = nullcontext()
    if args.tensor_diffuse_reference:
        if not cuda or not lambertian.HAS_CUDA_LAMBERTIAN:
            raise ValueError("A CUDA build with native Lambertian scattering is required for this comparison")
        streamed_backend = patch.object(lambertian, "lambertian_field", counted)
        reference = patch.object(lambertian, "HAS_CUDA_LAMBERTIAN", False)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
    start = perf_counter()
    with streamed_backend:
        streamed = solver(scene, output="coverage", tx_batch_size=args.batch, **options)
    if cuda:
        torch.cuda.synchronize()
    elapsed = perf_counter() - start
    peak = (torch.cuda.max_memory_allocated() - baseline) / 2**20 if cuda else None
    if args.tensor_diffuse_reference and not native_rays:
        raise RuntimeError("The streamed solve did not exercise native Lambertian scattering")
    with reference:
        dense = solver(scene, tx_batch_size=args.reference_batch, **options)
    power = dense.rss
    rss, row = power.max(0)
    other = power.scatter_(0, row[None], 0.).sum(0)
    sinr = rss / (other + scene.thermal_noise_power)
    assert rss.isfinite().all() and other.isfinite().all() and (other > 0).any()
    assert torch.equal(streamed.cell_ind, row.masked_fill(rss == 0, -1))
    for actual, reference in [(streamed.rss, rss), (streamed.interference, other), (streamed.sinr, sinr)]:
        torch.testing.assert_close(actual, reference, rtol=2e-5, atol=0.)
    direct = solver(scene, output="coverage", max_depth=0, center=options["center"],
                    size=options["size"], cell_size=options["cell_size"])
    changed = (streamed.rss > direct.rss * 1.001).sum().item()
    assert changed > 0
    return dict(torch=torch.__version__, device=args.device, triangles=len(scene.bvh["tri_v0"]),
                sites=args.sites, samples=args.samples, depth=args.depth, cells=rss.numel(),
                batch=args.batch, reference_batch=args.reference_batch,
                tensor_diffuse_reference=args.tensor_diffuse_reference,
                native_diffuse_rays=native_rays if args.tensor_diffuse_reference else None,
                stronger_cells=changed, covered_cells=(rss > 0).sum().item(),
                streamed_seconds=elapsed, peak_mib=peak)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--scene", type=Path,
                        default=Path("refCode/sionna-rt/src/sionna/rt/scenes/munich/munich.xml"))
    parser.add_argument("--sites", type=int, default=100)
    parser.add_argument("--samples", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--reference-batch", type=int, default=7)
    parser.add_argument("--tensor-diffuse-reference", action="store_true",
                        help="Use the PyTorch Lambertian field transfer for the dense reference only")
    args = parser.parse_args()
    if min(args.sites, args.depth, args.samples, args.batch, args.reference_batch) <= 0:
        parser.error("Sites, depth, samples and batch sizes must be positive")
    print(json.dumps(run(args), indent=2))

"""Compare flat and spatial mirror searches on Sionna RT scenes.

Run `python bench/rt/reflected_diffraction.py` for the 16-target street
or add `--scene munich` for one link on the complete Munich mesh. Both
searches use the installed package and the same precomputed wedges and
planes. One ray warms up each BVH operation before timing. The first
tree search includes construction of the spatial index.
"""

import argparse
from dataclasses import fields
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

import sionna_rs.rt as rt
from sionna_rs.rt.utils import reflected_wedges as rw
from sionna_rs.rt.utils.wedges import wedges


def _case(name, device):
    if name == "munich":
        root = Path(__file__).resolve().parents[2]
        xml = root / "refCode/sionna-rt/src/sionna/rt/scenes/munich/munich.xml"
        scene = rt.load_scene(str(xml), merge_shapes=True, device=device)
        return scene, [0., 0., 30.], [[25., 5., 1.5]]
    scene = rt.load_scene(rt.scenes.simple_street_canyon_with_cars,
                          merge_shapes=False, device=device)
    targets = [[x, y, 1.5] for x in range(-8, 8, 2) for y in (-2, 2)]
    return scene, [-21., 2., 10.], targets


@torch.no_grad()
def run(args):
    scene, source, targets = _case(args.scene, args.device)
    edges = wedges(scene)
    planes = rw._planes(scene)
    pairs = len(edges.length) * len(planes.equations)
    visible = rw._visible
    candidates = 0

    def counted(scene, w, table, rows, source, targets):
        nonlocal candidates
        candidates += len(rows)
        return visible(scene, w, table, rows, source, targets)

    def synchronize():
        if scene.device.type == "cuda":
            torch.cuda.synchronize(scene.device)

    # Lazy PyTorch initialization on the first ray query otherwise dominates
    # the smaller case. Neither pass below constructs a wedge tree.
    origin = torch.tensor([source], device=scene.device)
    direction = torch.tensor([targets[0]], device=scene.device) - origin
    scene.trace_closest(origin, direction)
    scene.trace_occluded(origin, direction)
    timings = {"flat": [], "tree": []}
    counts = {}
    reference = None
    for trial in range(args.repeat):
        # Alternate order so that warm caches do not always favour the tree.
        modes = [("tree", 0), ("flat", pairs + 1)]
        for mode, threshold in (reversed(modes) if trial % 2 else modes):
            candidates = 0
            with patch.object(rw, "_TREE_THRESHOLD", threshold), patch.object(rw, "_visible", counted):
                synchronize()
                start = perf_counter()
                paths = rw.reflected_diffraction_paths(
                    scene, source, targets, geometry=edges, planes=planes,
                )
                synchronize()
                timings[mode].append(perf_counter() - start)
            assert counts.setdefault(mode, candidates) == candidates
            if reference is None:
                reference = paths
                assert len(paths.target), "Expected at least one reflected diffraction path"
            else:
                # Check all fields in the original path order, including IDs,
                # both vertices, face orientation and the sequence of events.
                for field in fields(reference):
                    torch.testing.assert_close(getattr(paths, field.name), getattr(reference, field.name),
                                               rtol=0., atol=0.)

    elapsed = {mode: median(values) for mode, values in timings.items()}
    return dict(
        scene=args.scene, device=args.device, torch_version=torch.__version__,
        torch_threads=torch.get_num_threads(), rayon_threads=os.environ.get("RAYON_NUM_THREADS"),
        source=source, targets=len(targets), triangles=len(scene.bvh["tri_v0"]),
        wedges=len(edges.length), planes=len(planes.equations),
        possible_candidates=2 * len(targets) * pairs, tested_candidates=counts,
        visible_paths=len(reference.target), identical=True,
        seconds=timings, median_seconds=elapsed, speedup=elapsed["flat"] / elapsed["tree"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=("street", "munich"), default="street")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeat", type=int, help="Trials per mode (street 3, Munich 1)")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.repeat is None:
        args.repeat = 1 if args.scene == "munich" else 3
    if min(args.repeat, args.threads) < 1:
        parser.error("repeat and threads must be positive")
    torch.set_num_threads(args.threads)
    os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    print(json.dumps(run(args), indent=2))

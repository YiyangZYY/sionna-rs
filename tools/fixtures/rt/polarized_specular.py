"""Record oblique specular beams with Sionna RT 2.2.1's RadioMapSolver.

Use a finite dielectric slab to separate the TE and TM powers at each cell.
"""

from importlib.metadata import version
from pathlib import Path

import numpy as np
import sionna.rt as rt
import mitsuba as mi


def main():
    release = version("sionna-rt")
    if release != "2.2.1":
        raise RuntimeError(f"Expected Sionna RT 2.2.1, found {release}")

    scene = rt.load_scene(rt.scene.simple_reflector)
    scene.frequency = 3.5e9
    next(iter(scene.objects.values())).radio_material = rt.RadioMaterial(
        "dielectric", thickness=.018, relative_permittivity=4., conductivity=.08,
    )
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=2, pattern="iso", polarization="VH")
    positions = [[-.4, 0., .3]] * 3
    orientations = [[0., 0., 0.], [0., 0., 0.], [.3, .4, .6]]
    for i, (position, angles) in enumerate(zip(positions, orientations, strict=True)):
        scene.add(rt.Transmitter(f"tx{i}", position=position, orientation=angles))

    # Vertical, horizontal, then a complex beam on a tilted two-element panel.
    weights = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [1, 1j, -1j, .5]], dtype=np.complex64)
    split = tuple(mi.TensorXf(np.ascontiguousarray(x)) for x in (weights.real, weights.imag))
    samples = 32_768
    result = rt.RadioMapSolver()(
        scene, center=[.4, 0., .3], size=[.4, .4], cell_size=[.2, .2], orientation=[0., 0., 0.],
        samples_per_tx=samples, max_depth=1, los=False, refraction=False, precoding_vec=split,
    )
    out = Path(__file__).resolve().parents[3] / "fixtures/rt/polarized_specular.npz"
    np.savez_compressed(
        out, version=release, positions=positions, orientations=orientations, weights=weights,
        samples_per_tx=samples, path_gain=result.path_gain.numpy(),
    )


if __name__ == "__main__":
    main()

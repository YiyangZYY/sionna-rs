"""Sample one-bounce diffuse maps with Sionna RT 2.2.1's RadioMapSolver.

Keep independent replicates because Mitsuba and PyTorch sample different
outgoing directions even when given the same numerical seed.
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
        scattering_coefficient=.7, xpd_coefficient=.25, scattering_pattern="lambertian",
    )
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=2, pattern="iso", polarization="VH")
    positions = [[-.06, .04, .2]] * 3
    orientations = [[0., 0., 0.], [0., 0., 0.], [.3, .4, .6]]
    for i, (position, angles) in enumerate(zip(positions, orientations, strict=True)):
        scene.add(rt.Transmitter(f"tx{i}", position=position, orientation=angles))

    # V and H ports on a level panel, then a complex dual-polarized beam.
    weights = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [1, 1j, -1j, .5]], dtype=np.complex64)
    split = tuple(mi.TensorXf(np.ascontiguousarray(x)) for x in (weights.real, weights.imag))
    samples = 16_384
    seeds = np.arange(16)
    gains = []
    solver = rt.RadioMapSolver()
    for seed in seeds:
        result = solver(
            scene, center=[0., 0., .15], size=[2., 2.], cell_size=[1., 1.], orientation=[0., 0., 0.],
            samples_per_tx=samples, max_depth=1, los=False, specular_reflection=False,
            refraction=False, diffuse_reflection=True, precoding_vec=split, seed=int(seed),
        )
        gains.append(result.path_gain.numpy().copy())

    out = Path(__file__).resolve().parents[3] / "fixtures/rt/diffuse_map.npz"
    np.savez_compressed(
        out, version=release, positions=positions, orientations=orientations, weights=weights,
        samples_per_tx=samples, seeds=seeds, path_gain=np.stack(gains),
    )


if __name__ == "__main__":
    main()

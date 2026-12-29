"""Record a dielectric sheet with a dual-polarized TX using Sionna RT 2.2.1."""

from importlib.metadata import version
from pathlib import Path

import numpy as np
import sionna.rt as rt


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
    scene.add(rt.Transmitter("tx", position=[-.4, 0., .3], orientation=[.3, .4, .6]))
    result = rt.RadioMapSolver()(
        scene, center=[.4, 0., -.3], size=[.4, .4], cell_size=[.2, .2], orientation=[0., 0., 0.],
        samples_per_tx=32_768, max_depth=1, los=False, specular_reflection=False, refraction=True,
    )
    out = Path(__file__).resolve().parents[3] / "fixtures/rt/transmission.npz"
    np.savez_compressed(out, version=release, path_gain=result.path_gain.numpy())


if __name__ == "__main__":
    main()

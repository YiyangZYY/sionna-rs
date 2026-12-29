"""Generate dual-polarized single-wedge paths with Sionna RT 2.2.1."""

from pathlib import Path

import numpy as np
import sionna
import sionna.rt as rt


def main():
    scene = rt.load_scene(rt.scene.simple_wedge)
    scene.frequency = 3.5e9
    scene.tx_array = scene.rx_array = rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="VH",
    )
    tx = np.array([[-10, -10, 1], [10, 5, -3]], dtype=np.float32)
    rx = np.array([[10, 5, 0], [-15, -2, 0], [9, 10, 4]], dtype=np.float32)
    for i, pos in enumerate(tx):
        scene.add(rt.Transmitter(f"tx{i}", position=pos.tolist()))
    for i, pos in enumerate(rx):
        scene.add(rt.Receiver(f"rx{i}", position=pos.tolist()))
    solver = rt.PathSolver()
    solver.loop_mode = "evaluated"
    paths = solver(
        scene, max_depth=1, samples_per_src=16384, los=False,
        specular_reflection=False, refraction=False, diffraction=True,
    )
    assert paths.valid.shape == (len(rx), len(tx), 1) and np.asarray(paths.valid).all()
    real, imag = paths.a
    out = Path(__file__).resolve().parents[3] / "fixtures" / "rt" / "diffraction.npz"
    np.savez_compressed(
        out, sionna_version=sionna.__version__, tx=tx, rx=rx,
        tau=np.asarray(paths.tau), vertices=np.asarray(paths.vertices),
        a=np.asarray(real) + 1j * np.asarray(imag),
    )


if __name__ == "__main__":
    main()

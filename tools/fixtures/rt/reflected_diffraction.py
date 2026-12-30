"""Generate reflection and diffraction pairs with Sionna RT 2.2.1's PathSolver."""

from importlib.metadata import version
from pathlib import Path

import numpy as np
import sionna.rt as rt
from sionna.rt.constants import InteractionType


def main():
    release = version("sionna-rt")
    if release != "2.2.1":
        raise RuntimeError(f"Expected Sionna RT 2.2.1, found {release}")
    scene = rt.load_scene(rt.scene.box_knife, merge_shapes=False)
    scene.frequency = 3.5e9
    scene.tx_array = scene.rx_array = rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="VH",
    )
    tx = np.array([[4, 1, 4], [3, -2, 3]], dtype=np.float32)
    rx = np.array([[-4, 1, 3], [-3, -1, 4]], dtype=np.float32)
    for i, pos in enumerate(tx):
        scene.add(rt.Transmitter(f"tx{i}", position=pos.tolist()))
    for i, pos in enumerate(rx):
        scene.add(rt.Receiver(f"rx{i}", position=pos.tolist()))

    solver = rt.PathSolver()
    solver.loop_mode = "evaluated"
    samples = 65_536
    paths = solver(
        scene, max_depth=2, samples_per_src=samples, los=False, specular_reflection=True,
        refraction=False, diffraction=True, seed=42,
    )

    # Keep just the two interaction orders. Native path slots can be permuted
    # between launches, so order the records by link, events and vertices.
    first, second = np.asarray(paths.interactions)
    spec, diff = InteractionType.SPECULAR, InteractionType.DIFFRACTION
    sd = (first == spec) & (second == diff)
    ds = (first == diff) & (second == spec)
    valid = np.asarray(paths.valid)
    assert ((sd & valid).any(-1) & (ds & valid).any(-1)).all()
    r, t, p = np.nonzero(valid & (sd | ds))
    events = np.asarray(paths.interactions)[:, r, t, p].T
    vertices = np.asarray(paths.vertices)[:, r, t, p].transpose(1, 0, 2)
    tau = np.asarray(paths.tau)[r, t, p]
    # Native paths.a contains complex polarization transfer before carrier phase.
    real, imag = paths.a
    a = np.asarray(real)[r, :, t, :, p] + 1j * np.asarray(imag)[r, :, t, :, p]
    order = np.lexsort((*vertices.reshape(len(p), -1).T[::-1], events[:, 0], t, r))

    out = Path(__file__).resolve().parents[3] / "fixtures/rt/reflected_diffraction.npz"
    np.savez_compressed(
        out, version=release, tx=tx, rx=rx, samples_per_src=samples,
        receiver=r[order], transmitter=t[order], interactions=events[order],
        vertices=vertices[order], tau=tau[order], a=a[order],
    )


if __name__ == "__main__":
    main()

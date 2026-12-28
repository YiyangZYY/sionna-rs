"""Record a small multi-transmitter LoS map from Sionna RT 2.2.1.

Run python tools/fixtures/rt/multi_tx.py on the reference CPU environment.
"""

from importlib.metadata import version
from pathlib import Path

import numpy as np
import sionna.rt as rt


def main():
    release = version("sionna-rt")
    if release != "2.2.1":
        raise RuntimeError(f"Expected Sionna RT 2.2.1, found {release}")
    scene = rt.load_scene()
    scene.frequency = 3.5e9
    scene.bandwidth = 20e6
    scene.temperature = 290.
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    names = ["west", "east", "north"]
    positions = [[-9., 1., 10.], [8., -2., 11.], [0., 12., 9.]]
    powers_dbm = [30., 33., 27.]
    for name, position, power in zip(names, positions, powers_dbm, strict=True):
        scene.add(rt.Transmitter(name, position=position, power_dbm=power))
    radio_map = rt.RadioMapSolver()(
        scene, center=[0., 0., 1.5], size=[24., 16.], cell_size=[4., 4.],
        orientation=[0., 0., 0.], max_depth=0, samples_per_tx=100_000,
    )
    out = Path(__file__).resolve().parents[3] / "fixtures/rt/multi_tx.npz"
    np.savez_compressed(
        out, version=release, names=names, positions=positions, powers_dbm=powers_dbm,
        path_gain=radio_map.path_gain.numpy(), rss=radio_map.rss.numpy(),
        sinr=radio_map.sinr.numpy(), association=radio_map.tx_association("rss").numpy(),
        strongest=radio_map.transmitter_radio_map("rss").numpy(),
    )


if __name__ == "__main__":
    main()

"""Test vectors for `phy/channel/tr38901/tdl`, from Sionna 2.2.1.

Writes `fixtures/phy/channel/tr38901/tdl.npz` in double precision on CPU:
delays, mean_powers, num_clusters, los, and (for LoS models) k_factor and
mean_power_los for every scalable profile (A–E, v19.2 and v16.1) and every
fixed-delay TS 38.101-4 profile (A10, A30, B100, C60, C300, D10, D30).

    python tools/fixtures/phy/channel/tr38901/tdl.py
"""

from pathlib import Path

import numpy as np
import sionna
from sionna.phy.channel.tr38901 import TDL

OUT = Path(__file__).parents[5] / "fixtures" / "phy" / "channel" / "tr38901"
VERSION = {"sionna_version": np.str_(sionna.__version__)}

SCALABLE = ["A", "B", "C", "D", "E"]
FIXED = ["A10", "A30", "B100", "C60", "C300", "D10", "D30"]


def record(arrays, prefix, tdl):
    arrays[f"{prefix}_delays"] = tdl.delays.cpu().numpy()
    arrays[f"{prefix}_powers"] = tdl.mean_powers.cpu().numpy()
    arrays[f"{prefix}_los"] = np.bool_(tdl.los)
    arrays[f"{prefix}_num_clusters"] = np.int64(tdl.num_clusters)
    if tdl.los:
        arrays[f"{prefix}_k_factor"] = np.float64(tdl.k_factor.item())
        arrays[f"{prefix}_los_power"] = np.float64(tdl.mean_power_los.item())


def main():
    arrays = {}
    for version in ("19.2", "16.1"):
        vtag = version.replace(".", "_")
        for m in SCALABLE:
            tdl = TDL(model=m, delay_spread=100e-9, carrier_frequency=3.5e9,
                      precision="double", device="cpu", spec_version=version)
            record(arrays, f"{m}_v{vtag}", tdl)

    for m in FIXED:
        tdl = TDL(model=m, carrier_frequency=3.5e9, precision="double", device="cpu")
        record(arrays, m, tdl)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "tdl.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays")


if __name__ == "__main__":
    main()

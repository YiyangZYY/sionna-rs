"""Test vectors for `phy/fec/plotting`.

Writes `fixtures/phy/fec/plotting.npz`: the analytic EXIT curves
(`get_exit_analytic`) of two example codes at two Eb/N0, and the line that
`plot_trajectory` draws for a short trajectory.

    python tools/fixtures/phy/fec/plotting.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import sionna  # noqa: E402
from sionna.phy.fec.coding import load_parity_check_examples  # noqa: E402
from sionna.phy.fec.plotting import (get_exit_analytic, plot_exit_chart,  # noqa: E402
                                     plot_trajectory)

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "fec"
VERSION = {"sionna_version": np.str_(sionna.__version__)}


def main():
    sionna.phy.config.device = "cpu"
    arrays = {}
    for pcm_id in (3, 4):
        pcm = load_parity_check_examples(pcm_id)[0]
        for ebno in (0.5, 2.0):
            mi_a, mi_ev, mi_ec = get_exit_analytic(pcm, ebno)
            tag = f"code{pcm_id}_{ebno}"
            arrays[f"{tag}_mi_a"], arrays[f"{tag}_mi_ev"] = mi_a, mi_ev
            arrays[f"{tag}_mi_ec"] = mi_ec
    mi_v = np.array([0.2, 0.35, 0.5, 0.7, 0.9])
    mi_c = np.array([0.3, 0.45, 0.65, 0.85, 0.95])
    plt = plot_exit_chart()
    plot_trajectory(plt, mi_v, mi_c, ebno=1.5)
    line = plt.gca().get_lines()[-1]
    arrays["traj_x"], arrays["traj_y"] = line.get_xdata(), line.get_ydata()
    arrays["traj_label"] = np.str_(line.get_label())

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "plotting.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()

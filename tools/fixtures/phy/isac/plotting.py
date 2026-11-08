"""Test vectors for `phy/isac/plotting`.

Writes `fixtures/phy/isac/plotting.npz`: for a random delay-Doppler spectrum
and a random angular spectrum, the values, axes edges or coordinates, colour
limits and labels that Sionna's plots draw, over the domains, scales and
normalisations, and for a one-row angular profile.

    python tools/fixtures/phy/isac/plotting.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import sionna  # noqa: E402
import torch  # noqa: E402
from sionna.phy.isac import plot_angular_scan, plot_delay_doppler  # noqa: E402

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "isac"
VERSION = {"sionna_version": np.str_(sionna.__version__)}
DD_CASES = {
    "index_db": dict(),
    "dd_lin": dict(fast_time_sample_rate=30.72e6, slow_time_sample_rate=14e3, scale="linear"),
    "rv_db_raw": dict(fast_time_sample_rate=30.72e6, slow_time_sample_rate=14e3,
                      wavelength=0.1, domain="range_velocity", normalize=False, db_floor=-60.0),
}


def mesh(ax):
    image = ax.collections[0]
    return image.get_array().data, image.get_coordinates(), image.get_clim()


def main():
    sionna.phy.config.device = "cpu"
    g = torch.Generator().manual_seed(4)
    arrays = {}
    dd = torch.rand(6, 9, generator=g, dtype=torch.float64) ** 4
    dd[2, 3] = 0.0
    arrays["dd"] = dd.numpy()
    for tag, kwargs in DD_CASES.items():
        fig, ax = plot_delay_doppler(dd, l_min=-2, **kwargs)
        values, coords, clim = mesh(ax)
        arrays.update({f"dd_{tag}_values": values, f"dd_{tag}_coords": coords,
                       f"dd_{tag}_clim": np.array(clim, dtype=float),
                       f"dd_{tag}_labels": np.array([ax.get_xlabel(), ax.get_ylabel(),
                                                     ax.get_title()])})
        plt.close(fig)

    ang = torch.rand(4, 7, generator=g, dtype=torch.float64)
    theta = torch.linspace(0.2, 2.9, 4, dtype=torch.float64)
    phi = torch.linspace(-3.0, 3.0, 7, dtype=torch.float64)
    arrays.update(ang=ang.numpy(), theta=theta.numpy(), phi=phi.numpy())
    fig, ax = plot_angular_scan(ang, theta, phi)
    values, coords, clim = mesh(ax)
    arrays.update(ang_values=values, ang_coords=coords, ang_clim=np.array(clim, dtype=float))
    plt.close(fig)
    fig, ax = plot_angular_scan(ang[:1], theta[:1], phi, display_unit="rad", scale="linear")
    line = ax.get_lines()[0]
    arrays["profile_x"], arrays["profile_y"] = line.get_xdata(), line.get_ydata()
    arrays["profile_labels"] = np.array([ax.get_xlabel(), ax.get_ylabel()])
    plt.close(fig)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "plotting.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()

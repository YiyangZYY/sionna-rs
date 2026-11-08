"""Tests for `phy/isac/plotting`, compared with Sionna 2.2.1
(`fixtures/phy/isac/plotting.npz`): what the plots draw."""

import numpy as np
import pytest
import torch
from conftest import load

from sionna_rs.phy.isac import plot_angular_scan, plot_delay_doppler

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DD_CASES = {
    "index_db": dict(),
    "dd_lin": dict(fast_time_sample_rate=30.72e6, slow_time_sample_rate=14e3, scale="linear"),
    "rv_db_raw": dict(fast_time_sample_rate=30.72e6, slow_time_sample_rate=14e3,
                      wavelength=0.1, domain="range_velocity", normalize=False, db_floor=-60.0),
}


@pytest.fixture(scope="module")
def f():
    return load("phy/isac/plotting.npz")


def mesh(ax):
    image = ax.collections[0]
    return image.get_array().data, image.get_coordinates(), image.get_clim()


@pytest.mark.parametrize("tag", list(DD_CASES))
def test_delay_doppler_plot_matches_sionna(f, tag):
    fig, ax = plot_delay_doppler(torch.from_numpy(f["dd"]), l_min=-2, **DD_CASES[tag])
    values, coords, clim = mesh(ax)
    np.testing.assert_allclose(values, f[f"dd_{tag}_values"], rtol=1e-14)
    np.testing.assert_allclose(coords, f[f"dd_{tag}_coords"], rtol=1e-14)
    assert np.array_equal(np.array(clim, dtype=float), f[f"dd_{tag}_clim"], equal_nan=True)
    assert [ax.get_xlabel(), ax.get_ylabel(), ax.get_title()] == list(f[f"dd_{tag}_labels"])
    plt.close(fig)


def test_angular_plots_match_sionna(f):
    ang, theta, phi = (torch.from_numpy(f[k]) for k in ("ang", "theta", "phi"))
    fig, ax = plot_angular_scan(ang, theta, phi)
    values, coords, clim = mesh(ax)
    np.testing.assert_allclose(values, f["ang_values"], rtol=1e-14)
    np.testing.assert_allclose(coords, f["ang_coords"], rtol=1e-14)
    assert np.array_equal(np.array(clim, dtype=float), f["ang_clim"])
    plt.close(fig)
    fig, ax = plot_angular_scan(ang[:1], theta[:1], phi, display_unit="rad", scale="linear")
    line = ax.get_lines()[0]
    np.testing.assert_allclose(line.get_xdata(), f["profile_x"])
    np.testing.assert_allclose(line.get_ydata(), f["profile_y"], rtol=1e-14)
    assert [ax.get_xlabel(), ax.get_ylabel()] == list(f["profile_labels"])
    plt.close(fig)


def test_plot_arguments_are_checked():
    spectrum = torch.ones(3, 4)
    with pytest.raises(ValueError, match="both be provided"):
        plot_delay_doppler(spectrum, fast_time_sample_rate=1e6)
    with pytest.raises(ValueError, match="wavelength"):
        plot_delay_doppler(spectrum, fast_time_sample_rate=1e6, slow_time_sample_rate=1e3,
                           domain="range_velocity")
    with pytest.raises(ValueError, match="non-negative"):
        plot_delay_doppler(-spectrum)
    with pytest.raises(ValueError, match="length 4"):
        plot_angular_scan(spectrum, torch.zeros(3), torch.zeros(5))
    plt.close("all")

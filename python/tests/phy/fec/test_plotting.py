"""Tests for `phy/fec/plotting`, compared with Sionna 2.2.1
(`fixtures/phy/fec/plotting.npz`)."""

import numpy as np
import pytest
from conftest import load

from sionna_rs.phy.fec.coding import load_parity_check_examples
from sionna_rs.phy.fec.plotting import get_exit_analytic, plot_exit_chart, plot_trajectory

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")


@pytest.fixture(scope="module")
def f():
    return load("phy/fec/plotting.npz")


@pytest.mark.parametrize("pcm_id", [3, 4])
@pytest.mark.parametrize("ebno", [0.5, 2.0])
def test_analytic_exit_curves_match_sionna(f, pcm_id, ebno):
    mi_a, mi_ev, mi_ec = get_exit_analytic(load_parity_check_examples(pcm_id)[0], ebno)
    tag = f"code{pcm_id}_{ebno}"
    assert np.array_equal(mi_a, f[f"{tag}_mi_a"])
    np.testing.assert_allclose(mi_ev, f[f"{tag}_mi_ev"], rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(mi_ec, f[f"{tag}_mi_ec"], rtol=1e-14, atol=1e-15)


def test_exit_chart_and_trajectory(f):
    import matplotlib.pyplot as plt
    mi_a, mi_ev, mi_ec = get_exit_analytic(load_parity_check_examples(3)[0], 1.0)
    chart = plot_exit_chart(mi_a, mi_ev, mi_ec)
    labels = [line.get_label() for line in chart.gca().get_lines()]
    assert labels == ["Check node", "Variable node"]
    plot_trajectory(chart, np.array([0.2, 0.35, 0.5, 0.7, 0.9]),
                    np.array([0.3, 0.45, 0.65, 0.85, 0.95]), ebno=1.5)
    line = chart.gca().get_lines()[-1]
    assert np.array_equal(line.get_xdata(), f["traj_x"])
    assert np.array_equal(line.get_ydata(), f["traj_y"])
    assert line.get_label() == str(f["traj_label"])
    plt.close("all")
    with pytest.raises(ValueError, match="mi_a cannot be None"):
        plot_exit_chart(mi_ev=mi_ev)
    with pytest.raises(ValueError, match="same length"):
        plot_trajectory(chart, np.zeros(3), np.zeros(4))

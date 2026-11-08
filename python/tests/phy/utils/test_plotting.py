"""Tests for `plot_ber` and `PlotBER` (`phy/utils/plotting`), by behaviour."""

import numpy as np
import pytest
import torch

from sionna_rs.phy.utils import PlotBER, plot_ber

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SNR = np.array([0.0, 1.0, 2.0])


def test_plot_ber_draws_each_curve(tmp_path):
    fig, ax = plot_ber([SNR, SNR], [np.array([0.1, 0.01, 1e-3]), np.array([0.5, 0.2, 0.05])],
                       legend=["a", "b"], is_bler=[False, True], ebno=False)
    lines = ax.get_lines()
    assert [line.get_linestyle() for line in lines] == ["-", "--"]
    assert ax.get_yscale() == "log" and ax.get_xlabel() == "$E_s/N_0$ (dB)"
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["a", "b"]
    plt.close(fig)
    path = tmp_path / "ber.png"
    plot_ber(SNR, np.array([0.1, 0.01, 1e-3]), save_fig=True, path=str(path))
    assert path.exists()
    with pytest.raises(ValueError, match="legend has invalid size"):
        plot_ber(SNR, [np.ones(3), np.ones(3)], legend=["only one"])
    with pytest.raises(ValueError, match="match its BER"):
        plot_ber(SNR, np.ones(2))


def test_plot_ber_collects_and_filters_curves():
    plots = PlotBER("test")
    plots.add(SNR, np.array([0.1, 0.01, 1e-3]), legend="ber")
    plots.add(SNR, np.array([0.5, 0.2, 0.05]), is_bler=True, legend="bler")
    assert plots.legend == ["ber", "bler"] and plots.is_bler == [False, True]
    plots()
    ax = plt.gca()
    assert len(ax.get_lines()) == 2 and ax.get_ylabel() == "BER / BLER"
    plots(show_ber=False)
    assert len(plt.gca().get_lines()) == 1 and plt.gca().get_ylabel() == "BLER"
    plots(SNR, np.array([0.2, 0.1, 0.05]), legend="extra", show_bler=False)
    assert len(plt.gca().get_lines()) == 2 and plt.gca().get_ylabel() == "BER"
    assert len(plots.ber) == 2  # the extra curve is not stored
    plots.remove(0)
    assert plots.legend == ["bler"]
    plots.reset()
    assert plots.ber == []
    plt.close("all")


def test_simulate_runs_sim_ber_and_stores_the_curves():
    def mc_fun(batch_size, ebno_db):
        bits = torch.randint(0, 2, (batch_size, 20), generator=torch.Generator().manual_seed(0))
        flipped = bits.clone()
        flipped[:, 0] = 1 - flipped[:, 0]  # one error per block, whatever the SNR
        return bits.float(), flipped.float()

    plots = PlotBER()
    ber, bler = plots.simulate(mc_fun, [0.0, 1.0], batch_size=10, max_mc_iter=2,
                               add_bler=True, legend="flip", verbose=False, show_fig=False)
    assert torch.allclose(ber, torch.full((2,), 0.05, dtype=ber.dtype))
    assert torch.allclose(bler, torch.ones(2, dtype=bler.dtype))
    assert plots.legend == ["flip", "flip (BLER)"] and plots.is_bler == [False, True]
    plots.simulate(mc_fun, [0.0], batch_size=10, max_mc_iter=1, add_results=False,
                   verbose=False, show_fig=False)
    assert len(plots.ber) == 2
    plt.close("all")

"""Smoke tests for all PHY `.show()` and `.show_topology()` plotting helpers."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from sionna_rs.phy.channel.topology import gen_single_sector_topology
from sionna_rs.phy.channel.tr38901 import (
    AntennaElement,
    AntennaPanel,
    HandheldUTArray,
    PanelArray,
    UMa,
)
from sionna_rs.phy.mapping import Constellation
from sionna_rs.phy.ofdm import KroneckerPilotPattern, ResourceGrid
from sionna_rs.phy.signal import HannWindow, RaisedCosineFilter


def test_constellation_and_ofdm_show():
    fig = Constellation("qam", 4).show(labels=True)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)

    rg = ResourceGrid(num_ofdm_symbols=14, fft_size=32, subcarrier_spacing=15e3,
                      num_tx=1, num_streams_per_tx=1, pilot_pattern="kronecker",
                      pilot_ofdm_symbol_indices=[2, 11])
    fig = rg.show()
    assert isinstance(fig, plt.Figure)
    plt.close(fig)

    pp = KroneckerPilotPattern(rg, pilot_ofdm_symbol_indices=[2, 11])
    figs = pp.show(show_pilot_ind=True)
    assert len(figs) == 1 and isinstance(figs[0], plt.Figure)
    for f in figs:
        plt.close(f)


def test_signal_filter_and_window_show():
    filt = RaisedCosineFilter(span_in_symbols=4, samples_per_symbol=4, beta=0.35)
    for resp, scale in [("impulse", "lin"), ("magnitude", "lin"), ("magnitude", "db")]:
        fig = filt.show(response=resp, scale=scale)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    win = HannWindow()
    win(torch.ones(16))
    for dom, scale in [("time", "lin"), ("frequency", "lin"), ("frequency", "db")]:
        fig = win.show(samples_per_symbol=4, domain=dom, scale=scale)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


def test_tr38901_antenna_and_topology_show():
    el = AntennaElement("38.901", 0.0)
    figs = el.show()
    assert len(figs) == 3
    for f in figs:
        plt.close(f)

    panel = AntennaPanel(2, 2, "dual", 0.5, 0.5)
    fig = panel.show()
    assert isinstance(fig, plt.Figure)
    plt.close(fig)

    arr = PanelArray(1, 2, polarization="dual", polarization_type="cross",
                     antenna_pattern="38.901", carrier_frequency=3.5e9)
    fig = arr.show()
    assert isinstance(fig, plt.Figure)
    plt.close(fig)
    for f in arr.show_element_radiation_pattern():
        plt.close(f)

    hh = HandheldUTArray(carrier_frequency=3.5e9)
    fig = hh.show()
    assert isinstance(fig, plt.Figure)
    plt.close(fig)
    for f in hh.show_element_radiation_pattern():
        plt.close(f)

    ut = PanelArray(1, 1, polarization="single", polarization_type="V",
                    antenna_pattern="omni", carrier_frequency=3.5e9)
    bs = PanelArray(1, 2, polarization="single", polarization_type="V",
                    antenna_pattern="38.901", carrier_frequency=3.5e9)
    ch = UMa(3.5e9, "low", ut, bs, "downlink")
    ch.set_topology(*gen_single_sector_topology(2, 3, "uma"))
    fig = ch.show_topology(bs_index=0, batch_index=0)
    assert isinstance(fig, plt.Figure)
    plt.close(fig)

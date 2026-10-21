"""Tests for 3GPP TR 38.901 antennas (`AntennaElement`, `PanelArray`, `Antenna`,
`AntennaArray`), `ChannelCoefficientsGenerator`, and `CDL` against Sionna 2.2.1."""

import math

import numpy as np
import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.channel import (
    GenerateOFDMChannel,
    OFDMChannel,
    TimeChannel,
    subcarrier_frequencies,
)
from sionna_rs.phy.channel.tr38901 import (
    CDL,
    Antenna,
    AntennaArray,
    AntennaElement,
    ChannelCoefficientsGenerator,
    PanelArray,
    Rays,
    Topology,
)
from sionna_rs.phy.ofdm import ResourceGrid


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_antennas_and_panel_array_match_sionna(device):
    f = load("phy/channel/tr38901/cdl.npz")
    theta = torch.from_numpy(f["ant_theta"]).to(device)
    phi = torch.from_numpy(f["ant_phi"]).to(device)

    for pat, slant in [("omni", 0.0), ("38.901", -math.pi / 4), ("38.901-handheld", math.pi / 3)]:
        el = AntennaElement(pat, slant_angle=slant, dtype=torch.float64, device=device)
        ft, fp = el.field(theta, phi)
        key = pat.replace(".", "_").replace("-", "_")
        assert rel(ft, f[f"ant_{key}_ft"]) < 1e-12
        assert rel(fp, f[f"ant_{key}_fp"]) < 1e-12

    fc = 3.5e9
    pa = PanelArray(
        num_rows_per_panel=2, num_cols_per_panel=2,
        polarization="dual", polarization_type="cross",
        antenna_pattern="38.901", carrier_frequency=fc,
        num_rows=2, num_cols=2,
        panel_vertical_spacing=2.0, panel_horizontal_spacing=2.5,
        dtype=torch.float64, device=device,
    )
    assert pa.num_ant == 32 and pa.num_panels == 4
    assert rel(pa.ant_pos, f["pa_ant_pos"]) < 1e-12
    assert np.array_equal(pa.ant_ind_pol1.cpu().numpy(), f["pa_ind_pol1"])
    assert np.array_equal(pa.ant_ind_pol2.cpu().numpy(), f["pa_ind_pol2"])

    ant = Antenna("single", "V", "omni", fc, device=device)
    assert ant.num_ant == 1
    arr = AntennaArray(2, 4, "dual", "VH", "38.901", fc, device=device)
    assert arr.num_ant == 16 and arr.num_panels == 1


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_channel_coefficients_generator_matches_sionna(device):
    f = load("phy/channel/tr38901/cdl.npz")
    fc = 3.5e9
    tx_arr = PanelArray(1, 2, "dual", "cross", "38.901", fc, dtype=torch.float64, device=device)
    rx_arr = PanelArray(2, 1, "dual", "VH", "38.901-handheld", fc, dtype=torch.float64, device=device)
    cir_gen = ChannelCoefficientsGenerator(fc, tx_arr, rx_arr, subclustering=False,
                                           dtype=torch.complex128, device=device)
    t = lambda k: torch.from_numpy(f[k]).to(device)
    rays = Rays(
        delays=t("cc_delays"), powers=t("cc_powers"),
        aoa=t("cc_aoa"), aod=t("cc_aod"), zoa=t("cc_zoa"), zod=t("cc_zod"),
        xpr=t("cc_xpr"), phases=t("cc_phases"),
    )
    for tag, is_los in [("nlos", False), ("los", True)]:
        topo = Topology(
            velocities=t("cc_vel"), moving_end="rx",
            los_aoa=t("cc_los_aoa"), los_aod=t("cc_los_aod"),
            los_zoa=t("cc_los_zoa"), los_zod=t("cc_los_zod"),
            los=torch.full((2, 1, 1), is_los, dtype=torch.bool, device=device),
            distance_3d=t("cc_dist3d"), tx_orientations=t("cc_tx_ori"), rx_orientations=t("cc_rx_ori"),
        )
        h, d = cir_gen(num_time_samples=5, sampling_frequency=15e3,
                       k_factor=t("cc_k_factor"), rays=rays, topology=topo)
        assert rel(h, f[f"cc_{tag}_h"]) < 1e-12
        assert rel(d, f[f"cc_{tag}_d"]) < 1e-12


@pytest.mark.parametrize("model", ["A", "B", "C", "D", "E"])
@pytest.mark.parametrize("direction", ["downlink", "uplink"])
def test_cdl_profiles_match_sionna(model, direction):
    f = load("phy/channel/tr38901/cdl.npz")
    fc = 3.5e9
    ut = Antenna("single", "V", "omni", fc, dtype=torch.float64)
    bs = Antenna("single", "V", "omni", fc, dtype=torch.float64)
    cdl = CDL(model, delay_spread=100e-9, carrier_frequency=fc,
              ut_array=ut, bs_array=bs, direction=direction, dtype=torch.complex128)
    p = f"cdl_{model}_{direction}"
    assert rel(cdl.delays, f[f"{p}_delays"]) < 1e-12
    assert rel(cdl.powers, f[f"{p}_powers"]) < 1e-12
    assert math.isclose(float(cdl.k_factor), float(f[f"{p}_k_factor"]), rel_tol=1e-12, abs_tol=1e-12)
    assert rel(cdl._aod, f[f"{p}_aod"]) < 1e-12
    assert rel(cdl._aoa, f[f"{p}_aoa"]) < 1e-12
    assert rel(cdl._zod, f[f"{p}_zod"]) < 1e-12
    assert rel(cdl._zoa, f[f"{p}_zoa"]) < 1e-12


@pytest.mark.parametrize("model", ["A", "D"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_cdl_power_and_ofdm_frequency_correlation(model, device):
    """CDL with omni single-pol arrays has unit total power and OFDM frequency
    correlation matching the Fourier transform of its power delay profile."""
    fc = 3.5e9
    ut = Antenna("single", "V", "omni", fc, device=device)
    bs = Antenna("single", "V", "omni", fc, device=device)
    gen = torch.Generator(device=device).manual_seed(55)
    cdl = CDL(model, delay_spread=300e-9, carrier_frequency=fc,
              ut_array=ut, bs_array=bs, direction="downlink",
              min_speed=3.0, max_speed=3.0, device=device, generator=gen)

    rg = ResourceGrid(num_ofdm_symbols=4, fft_size=64, subcarrier_spacing=30e3,
                      cyclic_prefix_length=16, device=device)
    h_freq = GenerateOFDMChannel(cdl, rg, device=device)(batch_size=3000)
    assert h_freq.shape == (3000, 1, 1, 1, 1, 4, 64)

    # Unit average energy per resource element for omni single-pol arrays.
    mean_energy = float(h_freq.abs().square().mean())
    assert abs(mean_energy - 1.0) < 0.05

    # Empirical frequency correlation vs analytical PDP Fourier transform.
    h0 = h_freq[:, 0, 0, 0, 0, 0, :]
    r_emp = (h0 * h0[:, :1].conj()).mean(dim=0).cpu().numpy()
    freqs = subcarrier_frequencies(64, 30e3).numpy()
    df = freqs - freqs[0]
    delays = cdl.delays.cpu().numpy()
    powers = cdl.powers.cpu().numpy()
    if cdl.has_los:
        kf = float(cdl.k_factor)
        eff_powers = powers / (kf + 1.0)
        eff_powers[0] += kf / (kf + 1.0)
    else:
        eff_powers = powers
    r_theory = np.sum(eff_powers[:, None] * np.exp(-2j * np.pi * delays[:, None] * df[None, :]), axis=0)
    assert np.max(np.abs(r_emp - r_theory)) < 0.05

    # Smoke test MIMO CDL through OFDMChannel and TimeChannel.
    bs_mimo = AntennaArray(2, 2, "dual", "cross", "38.901", fc, device=device)
    ut_mimo = AntennaArray(1, 2, "single", "V", "omni", fc, device=device)
    cdl_mimo = CDL(model, delay_spread=100e-9, carrier_frequency=fc,
                   ut_array=ut_mimo, bs_array=bs_mimo, direction="downlink",
                   device=device, generator=gen)
    ofdm_ch = OFDMChannel(cdl_mimo, rg, return_channel=True, device=device, generator=gen)
    x = torch.randn(4, 1, bs_mimo.num_ant, 4, 64, dtype=torch.complex64, device=device)
    y, h = ofdm_ch(x, no=0.1)
    assert y.shape == (4, 1, ut_mimo.num_ant, 4, 64)
    assert h.shape == (4, 1, ut_mimo.num_ant, 1, bs_mimo.num_ant, 4, 64)

    time_ch = TimeChannel(cdl_mimo, rg.bandwidth, num_time_samples=32, l_min=-4, l_max=8,
                          return_channel=True, device=device, generator=gen)
    xt = torch.randn(4, 1, bs_mimo.num_ant, 32, dtype=torch.complex64, device=device)
    yt, ht = time_ch(xt, no=0.1)
    assert yt.shape == (4, 1, ut_mimo.num_ant, 32 + 12)
    assert ht.shape == (4, 1, ut_mimo.num_ant, 1, bs_mimo.num_ant, 32 + 12, 13)

"""Tests for `phy/channel` OFDM and time-domain helpers and blocks against Sionna 2.2.1."""

import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.channel import (
    ApplyOFDMChannel,
    ApplyTimeChannel,
    GenerateOFDMChannel,
    GenerateTimeChannel,
    OFDMChannel,
    RayleighBlockFading,
    TimeChannel,
    cir_to_ofdm_channel,
    cir_to_time_channel,
    subcarrier_frequencies,
    time_frequency_vector,
    time_lag_discrete_time_channel,
)
from sionna_rs.phy.ofdm import ResourceGrid


def test_frequency_and_time_lag_helpers_match_sionna():
    f = load("phy/channel/ofdm_time.npz")
    assert rel(subcarrier_frequencies(16, 30e3, dtype=torch.float64), f["freqs_even"]) < 1e-14
    assert rel(subcarrier_frequencies(15, 30e3, dtype=torch.float64), f["freqs_odd"]) < 1e-14

    t_e, f_e = time_frequency_vector(16, 1e-6, dtype=torch.float64)
    t_o, f_o = time_frequency_vector(15, 1e-6, dtype=torch.float64)
    assert rel(t_e, f["tf_t_even"]) < 1e-14
    assert rel(f_e, f["tf_f_even"]) < 1e-14
    assert rel(t_o, f["tf_t_odd"]) < 1e-14
    assert rel(f_o, f["tf_f_odd"]) < 1e-14

    assert time_lag_discrete_time_channel(20e6) == (-6, 66)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_cir_conversions_and_apply_channels_match_sionna(device):
    f = load("phy/channel/ofdm_time.npz")
    a = torch.from_numpy(f["a"]).to(device)
    tau_4d = torch.from_numpy(f["tau_4d"]).to(device)
    tau_6d = torch.from_numpy(f["tau_6d"]).to(device)
    freqs = subcarrier_frequencies(16, 30e3, dtype=torch.float64, device=device)

    assert rel(cir_to_ofdm_channel(freqs, a, tau_4d, normalize=False), f["h_ofdm_4d"]) < 1e-12
    assert rel(cir_to_ofdm_channel(freqs, a, tau_4d, normalize=True), f["h_ofdm_4d_norm"]) < 1e-12
    assert rel(cir_to_ofdm_channel(freqs, a, tau_6d, normalize=False), f["h_ofdm_6d"]) < 1e-12

    bw, l_min, l_max = 1e6, -4, 6
    assert rel(cir_to_time_channel(bw, a, tau_4d, l_min, l_max, normalize=False), f["h_time_4d"]) < 1e-12
    assert rel(cir_to_time_channel(bw, a, tau_4d, l_min, l_max, normalize=True), f["h_time_4d_norm"]) < 1e-12
    assert rel(cir_to_time_channel(bw, a, tau_6d, l_min, l_max, normalize=False), f["h_time_6d"]) < 1e-12

    x_ofdm = torch.from_numpy(f["x_ofdm"]).to(device)
    h_ofdm = torch.from_numpy(f["h_ofdm_4d"]).to(device)
    assert rel(ApplyOFDMChannel()(x_ofdm, h_ofdm), f["y_ofdm"]) < 1e-12

    x_time = torch.from_numpy(f["x_time"]).to(device)
    h_time = torch.from_numpy(f["h_time_apply"]).to(device)
    l_tot = l_max - l_min + 1
    assert rel(ApplyTimeChannel(12, l_tot, device=device)(x_time, h_time), f["y_time"]) < 1e-12


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_ofdm_and_time_channel_wrappers_with_rayleigh_block_fading(device):
    rg = ResourceGrid(num_ofdm_symbols=6, fft_size=32, subcarrier_spacing=30e3,
                      cyclic_prefix_length=4, device=device)
    gen = torch.Generator(device=device).manual_seed(11)
    model = RayleighBlockFading(num_rx=1, num_rx_ant=2, num_tx=1, num_tx_ant=3,
                                device=device, generator=gen)

    # GenerateOFDMChannel & OFDMChannel
    h_gen = GenerateOFDMChannel(model, rg, normalize_channel=True, device=device)(batch_size=8)
    assert h_gen.shape == (8, 1, 2, 1, 3, 6, 32)
    energy_ofdm = h_gen.abs().square().mean(dim=(2, 4, 5, 6))
    assert torch.allclose(energy_ofdm, torch.ones_like(energy_ofdm), atol=1e-5)

    ofdm_ch = OFDMChannel(model, rg, return_channel=True, device=device, generator=gen)
    x_ofdm = torch.zeros(8, 1, 3, 6, 32, dtype=torch.complex64, device=device)
    y_ofdm, h_ofdm = ofdm_ch(x_ofdm, no=0.25)
    assert y_ofdm.shape == (8, 1, 2, 6, 32)
    assert h_ofdm.shape == (8, 1, 2, 1, 3, 6, 32)
    # Zero input -> pure AWGN with variance ~0.25.
    assert abs(float(y_ofdm.abs().square().mean()) - 0.25) < 0.05

    # GenerateTimeChannel & TimeChannel
    num_t, l_min, l_max = 40, -3, 5
    l_tot = l_max - l_min + 1
    h_t = GenerateTimeChannel(model, rg.bandwidth, num_t, l_min, l_max, normalize_channel=True)(batch_size=8)
    assert h_t.shape == (8, 1, 2, 1, 3, num_t + l_tot - 1, l_tot)
    energy_t = h_t.abs().square().sum(dim=6).mean(dim=(2, 4, 5))
    assert torch.allclose(energy_t, torch.ones_like(energy_t), atol=1e-5)

    time_ch = TimeChannel(model, rg.bandwidth, num_t, l_min=l_min, l_max=l_max,
                          return_channel=True, device=device, generator=gen)
    x_t = torch.zeros(8, 1, 3, num_t, dtype=torch.complex64, device=device)
    y_t, h_t2 = time_ch(x_t, no=0.25)
    assert y_t.shape == (8, 1, 2, num_t + l_tot - 1)
    assert h_t2.shape == (8, 1, 2, 1, 3, num_t + l_tot - 1, l_tot)
    assert abs(float(y_t.abs().square().mean()) - 0.25) < 0.06

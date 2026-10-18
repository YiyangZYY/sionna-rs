"""Tests for 3GPP TR 38.901 `TDL`: Sionna 2.2.1 PDP parity, statistical time
autocorrelation (Bessel J0), spatial correlation, and end-to-end OFDM frequency
correlation."""

import math

import numpy as np
import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.channel import (
    GenerateOFDMChannel,
    OFDMChannel,
    TimeChannel,
    exp_corr_mat,
    one_ring_corr_mat,
    subcarrier_frequencies,
)
from sionna_rs.phy.channel.tr38901 import TDL
from sionna_rs.phy.ofdm import ResourceGrid

SCALABLE = ["A", "B", "C", "D", "E"]
FIXED = ["A10", "A30", "B100", "C60", "C300", "D10", "D30"]


def _j0(x: np.ndarray) -> np.ndarray:
    """Zeroth-order Bessel function J_0(x) via power series (exact for |x| <= 12)."""
    x = np.asarray(x, dtype=np.float64)
    term = np.ones_like(x)
    out = np.ones_like(x)
    for k in range(1, 30):
        term = -term * (x * x) / (4.0 * k * k)
        out = out + term
    return out


@pytest.mark.parametrize("version", ["19.2", "16.1"])
@pytest.mark.parametrize("model", SCALABLE)
def test_tdl_scalable_profiles_match_sionna(model, version):
    f = load("phy/channel/tr38901/tdl.npz")
    prefix = f"{model}_v{version.replace('.', '_')}"
    tdl = TDL(model=model, delay_spread=100e-9, carrier_frequency=3.5e9,
              dtype=torch.complex128, spec_version=version)
    assert tdl.los == bool(f[f"{prefix}_los"])
    assert tdl.num_clusters == int(f[f"{prefix}_num_clusters"])
    assert rel(tdl.delays, f[f"{prefix}_delays"]) < 1e-12
    assert rel(tdl.mean_powers, f[f"{prefix}_powers"]) < 1e-12
    assert math.isclose(float(tdl.mean_powers.sum()), 1.0, rel_tol=1e-12)
    if tdl.los:
        assert math.isclose(float(tdl.k_factor), float(f[f"{prefix}_k_factor"]), rel_tol=1e-12)
        assert math.isclose(float(tdl.mean_power_los), float(f[f"{prefix}_los_power"]), rel_tol=1e-12)


@pytest.mark.parametrize("model", FIXED)
def test_tdl_fixed_profiles_match_sionna(model):
    f = load("phy/channel/tr38901/tdl.npz")
    tdl = TDL(model=model, carrier_frequency=3.5e9, dtype=torch.complex128)
    assert tdl.los == bool(f[f"{model}_los"])
    assert tdl.num_clusters == int(f[f"{model}_num_clusters"])
    assert rel(tdl.delays, f[f"{model}_delays"]) < 1e-12
    assert rel(tdl.mean_powers, f[f"{model}_powers"]) < 1e-12
    assert math.isclose(float(tdl.mean_powers.sum()), 1.0, rel_tol=1e-12)


def test_tdl_custom_profile_and_delay_spread_scaling():
    tdl = TDL(model="custom", carrier_frequency=3.5e9,
              delays=[0.0, 50e-9, 150e-9], powers=[0.0, -3.0, -6.0],
              dtype=torch.complex128)
    assert tdl.num_clusters == 3 and not tdl.los
    assert math.isclose(float(tdl.mean_powers.sum()), 1.0, rel_tol=1e-12)
    assert torch.allclose(tdl.delays, torch.tensor([0.0, 50e-9, 150e-9], dtype=torch.float64))

    tdl_a = TDL(model="A", delay_spread=100e-9, carrier_frequency=3.5e9, dtype=torch.complex128)
    d1 = tdl_a.delays.clone()
    tdl_a.delay_spread = 300e-9
    assert torch.allclose(tdl_a.delays, 3.0 * d1, rtol=1e-12)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_tdl_power_and_doppler_autocorrelation_match_bessel_j0(device):
    """TDL-A time evolution has unit total power and autocorrelation J_0(2*pi*f_d*dt)."""
    fc = 3.5e9
    speed = 30.0  # f_d = 30 / c * 3.5e9 ≈ 350.24 Hz
    fs = 4000.0   # dt = 0.25 ms
    num_t = 16
    gen = torch.Generator(device=device).manual_seed(42)
    tdl = TDL(model="A", delay_spread=100e-9, carrier_frequency=fc,
              min_speed=speed, max_speed=speed, num_sinusoids=32,
              device=device, generator=gen)
    a, tau = tdl(batch_size=8000, num_time_steps=num_t, sampling_frequency=fs)
    assert a.shape == (8000, 1, 1, 1, 1, tdl.num_clusters, num_t)
    assert tau.shape == (8000, 1, 1, tdl.num_clusters)

    # Unit average total power across taps.
    total_power = float(a.abs().square().sum(dim=5).mean())
    assert abs(total_power - 1.0) < 0.03

    # Normalized autocorrelation across lags: E[h(t) h*(0)] / E[|h(0)|^2] ≈ J_0(2*pi*f_d*t).
    # Sum over taps (taps are independent -> total autocorrelation is J_0(2*pi*f_d*t)).
    h_sum = a[:, 0, 0, 0, 0, :, :]  # [B, P, T]
    r_emp = (h_sum * h_sum[:, :, :1].conj()).sum(dim=1).mean(dim=0).real.cpu().numpy()
    f_d = speed / 299_792_458.0 * fc
    dt = np.arange(num_t) / fs
    r_expected = _j0(2.0 * np.pi * f_d * dt)
    assert np.max(np.abs(r_emp - r_expected)) < 0.04


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_tdl_los_power_and_spatial_correlation(device):
    gen = torch.Generator(device=device).manual_seed(7)
    rx_corr = exp_corr_mat(0.7 + 0.1j, 2, device=device)
    tx_corr = one_ring_corr_mat(30.0, 2, device=device)
    tdl = TDL(model="D", delay_spread=100e-9, carrier_frequency=3.5e9,
              num_rx_ant=2, num_tx_ant=2, rx_corr_mat=rx_corr, tx_corr_mat=tx_corr,
              device=device, generator=gen)
    a, _ = tdl(batch_size=4000, num_time_steps=1, sampling_frequency=15e3)
    # Tap 1 (NLoS tap) should have empirical RX covariance ≈ mean_powers[1] * rx_corr.
    h1 = a[:, 0, :, 0, :, 1, 0]  # [B, Rx, Tx]
    emp_rx = torch.einsum("brt,bst->rs", h1, h1.conj()) / (h1.shape[0] * h1.shape[2])
    expected_rx = tdl.mean_powers[1] * rx_corr
    assert torch.allclose(emp_rx, expected_rx, atol=0.02, rtol=0.1)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_tdl_over_ofdm_frequency_correlation_matches_pdp_fourier_transform(device):
    """End-to-end TDL -> OFDMChannel: frequency correlation R_H(df) = sum_p P_p exp(-j 2 pi df tau_p)."""
    rg = ResourceGrid(num_ofdm_symbols=4, fft_size=64, subcarrier_spacing=30e3,
                      cyclic_prefix_length=16, device=device)
    gen = torch.Generator(device=device).manual_seed(123)
    tdl = TDL(model="C", delay_spread=300e-9, carrier_frequency=3.5e9,
              min_speed=3.0, max_speed=3.0, device=device, generator=gen)

    gen_ch = GenerateOFDMChannel(tdl, rg, device=device)
    h_freq = gen_ch(batch_size=4000)  # [B, 1, 1, 1, 1, S, F]
    assert h_freq.shape == (4000, 1, 1, 1, 1, 4, 64)

    # Empirical frequency correlation relative to subcarrier 0.
    h0 = h_freq[:, 0, 0, 0, 0, 0, :]  # [B, F]
    r_emp = (h0 * h0[:, :1].conj()).mean(dim=0).cpu().numpy()

    # Analytical Fourier transform of the TDL power delay profile.
    freqs = subcarrier_frequencies(64, 30e3).numpy()
    df = freqs - freqs[0]
    delays = tdl.delays.cpu().numpy()
    powers = tdl.mean_powers.cpu().numpy()
    r_theory = np.sum(powers[:, None] * np.exp(-2j * np.pi * delays[:, None] * df[None, :]), axis=0)
    assert np.max(np.abs(r_emp - r_theory)) < 0.04

    # Also smoke-test OFDMChannel and TimeChannel end-to-end with TDL.
    ofdm_ch = OFDMChannel(tdl, rg, return_channel=True, device=device, generator=gen)
    x = torch.randn(4, 1, 1, 4, 64, dtype=torch.complex64, device=device)
    y, h = ofdm_ch(x, no=0.1)
    assert y.shape == x.shape and h.shape == (4, 1, 1, 1, 1, 4, 64)

    time_ch = TimeChannel(tdl, rg.bandwidth, num_time_samples=64, l_min=-4, l_max=10,
                          return_channel=True, device=device, generator=gen)
    xt = torch.randn(4, 1, 1, 64, dtype=torch.complex64, device=device)
    yt, ht = time_ch(xt, no=0.1)
    assert yt.shape == (4, 1, 1, 64 + 14) and ht.shape == (4, 1, 1, 1, 1, 64 + 14, 15)

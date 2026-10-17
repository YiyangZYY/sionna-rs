"""Tests for the conversion, angle and correlation helpers in `phy/channel/utils` against Sionna 2.2.1."""

import numpy as np
import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.channel import (
    deg_2_rad,
    exp_corr_mat,
    ofdm_to_delay_doppler_channel,
    ofdm_to_time_channel,
    one_ring_corr_mat,
    rad_2_deg,
    time_to_doppler_channel,
    time_to_ofdm_channel,
    wrap_angle_0_360,
)
from sionna_rs.phy.ofdm import ResourceGrid

C128 = dict(dtype=torch.complex128)


@pytest.fixture(scope="module")
def f():
    return load("phy/channel/utils.npz")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_domain_conversions_match_sionna(f, device):
    rg = ResourceGrid(3, 16, 30e3, cyclic_prefix_length=4, **C128, device=device)
    h_t = torch.from_numpy(f["t2f_h_t"]).to(device)
    h_f = torch.from_numpy(f["f2t_h_f"]).to(device)
    assert rel(time_to_ofdm_channel(h_t, rg, -2), f["t2f_h_f"]) < 1e-12
    assert rel(ofdm_to_time_channel(h_f), f["f2t_all"]) < 1e-12
    assert rel(ofdm_to_time_channel(h_f, -3, 7), f["f2t_win"]) < 1e-12
    assert rel(time_to_doppler_channel(h_t), f["t2d"]) < 1e-12
    assert rel(ofdm_to_delay_doppler_channel(h_f, -3, 7), f["f2dd"]) < 1e-12


def test_ofdm_to_time_inverts_time_to_ofdm():
    # One time step per symbol and no cyclic prefix: the round trip is exact.
    rg = ResourceGrid(4, 32, 15e3, **C128)
    h_t = torch.randn(2, rg.num_time_samples, 9, **C128)
    h_f = time_to_ofdm_channel(h_t, rg, l_min=-3)
    back = ofdm_to_time_channel(h_f, l_min=-3, l_max=5)
    assert rel(back, h_t[:, ::32]) < 1e-12


def test_conversions_reject_bad_lags():
    rg = ResourceGrid(1, 8, 15e3, **C128)
    with pytest.raises(ValueError, match="fft_size"):
        time_to_ofdm_channel(torch.zeros(1, 8, 9, **C128), rg, 0)
    h_f = torch.zeros(2, 8, **C128)
    with pytest.raises(ValueError, match="l_min"):
        ofdm_to_time_channel(h_f, l_min=8)
    with pytest.raises(ValueError, match="l_max"):
        ofdm_to_time_channel(h_f, l_min=2, l_max=1)
    with pytest.raises(ValueError, match="lags requested"):
        ofdm_to_time_channel(h_f, l_min=0, l_max=8)


def test_angles_match_sionna(f):
    ang = torch.from_numpy(f["ang"])
    assert rel(deg_2_rad(ang), f["ang_rad"]) < 1e-15
    assert rel(rad_2_deg(ang), f["ang_deg"]) < 1e-15
    assert np.array_equal(wrap_angle_0_360(ang).numpy(), f["ang_wrap"])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_correlation_matrices_match_sionna(f, device):
    d = dict(**C128, device=device)
    assert rel(exp_corr_mat(0.7, 5, **d), f["exp_scalar"]) < 1e-14
    assert rel(exp_corr_mat(0.0, 4, **d), f["exp_zero"]) < 1e-14
    assert rel(exp_corr_mat(torch.from_numpy(f["exp_a"]), 6, **d), f["exp_batch"]) < 1e-14
    assert rel(one_ring_corr_mat(30.0, 8, **d), f["ring_scalar"]) < 1e-12
    phi = torch.from_numpy(f["ring_phi"])
    r = one_ring_corr_mat(phi, 6, d_h=0.7, sigma_phi_deg=10.0, **d)
    assert r.shape == (2, 3, 6, 6)
    assert rel(r, f["ring_batch"]) < 1e-12


def test_correlation_matrices_are_valid_covariances():
    # Hermitian with unit diagonal. Exponential ones are positive definite, so
    # `KroneckerModel` can factor them; one-ring ones are only semidefinite
    # (near-singular towards endfire).
    r_exp = exp_corr_mat(torch.tensor([0.95, 0.5j]), 8, **C128)
    r_ring = one_ring_corr_mat([20.0, -70.0], 8, **C128)
    for r in (r_exp, r_ring):
        assert torch.allclose(r, r.mH)
        assert torch.allclose(r.diagonal(dim1=-2, dim2=-1), torch.ones(1, **C128))
    torch.linalg.cholesky(r_exp)
    assert float(torch.linalg.eigvalsh(r_ring).min()) > -1e-12
    assert exp_corr_mat(0.5, 4).dtype == torch.complex64


def test_correlation_matrices_check_arguments():
    with pytest.raises(ValueError, match="smaller than one"):
        exp_corr_mat(torch.tensor([0.5, 1.0]), 4)
    with pytest.warns(UserWarning, match="sigma_phi_deg"):
        one_ring_corr_mat(0.0, 4, sigma_phi_deg=20.0)

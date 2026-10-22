"""Tests for `phy/mimo/utils` and `phy/mimo/equalization` against Sionna 2.2.1."""

import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.mimo import (
    complex2real_channel,
    complex2real_covariance,
    complex2real_matrix,
    complex2real_vector,
    lmmse_equalizer,
    lmmse_matrix,
    mf_equalizer,
    real2complex_channel,
    real2complex_covariance,
    real2complex_matrix,
    real2complex_vector,
    whiten_channel,
    zf_equalizer,
)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_complex2real_and_real2complex_match_sionna(device):
    f = load("phy/mimo/equalization.npz")
    y = torch.from_numpy(f["y"]).to(device)
    h = torch.from_numpy(f["h"]).to(device)
    s = torch.from_numpy(f["s"]).to(device)

    yr = complex2real_vector(y)
    hr = complex2real_matrix(h)
    sr = complex2real_covariance(s)
    assert rel(yr, f["yr"]) < 1e-12
    assert rel(hr, f["hr"]) < 1e-12
    assert rel(sr, f["sr"]) < 1e-12

    assert rel(real2complex_vector(yr), f["y_rt"]) < 1e-12
    assert rel(real2complex_matrix(hr), f["h_rt"]) < 1e-12
    assert rel(real2complex_covariance(sr), f["s_rt"]) < 1e-12

    yc, hc, sc = complex2real_channel(y, h, s)
    assert rel(yc, f["yc_ch"]) < 1e-12
    assert rel(hc, f["hc_ch"]) < 1e-12
    assert rel(sc, f["sc_ch"]) < 1e-12

    y_rt, h_rt, s_rt = real2complex_channel(yc, hc, sc)
    assert rel(y_rt, f["yc_ch_rt"]) < 1e-12
    assert rel(h_rt, f["hc_ch_rt"]) < 1e-12
    assert rel(s_rt, f["sc_ch_rt"]) < 1e-12


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_whiten_channel_matches_sionna(device):
    f = load("phy/mimo/equalization.npz")
    y = torch.from_numpy(f["y"]).to(device)
    h = torch.from_numpy(f["h"]).to(device)
    s = torch.from_numpy(f["s"]).to(device)

    yw, hw = whiten_channel(y, h, s, return_s=False)
    assert rel(yw, f["yw"]) < 1e-12
    assert rel(hw, f["hw"]) < 1e-12

    yw2, hw2, sw2 = whiten_channel(y, h, s, return_s=True)
    assert rel(yw2, f["yw"]) < 1e-12
    assert rel(hw2, f["hw"]) < 1e-12
    assert rel(sw2, f["sw"]) < 1e-12


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_mimo_equalizers_match_sionna(device):
    f = load("phy/mimo/equalization.npz")
    y = torch.from_numpy(f["y"]).to(device)
    h = torch.from_numpy(f["h"]).to(device)
    s = torch.from_numpy(f["s"]).to(device)

    assert rel(lmmse_matrix(h, s).resolve_conj(), f["g_lmmse_s"]) < 1e-12
    assert rel(lmmse_matrix(h, None).resolve_conj(), f["g_lmmse_none"]) < 1e-12

    xh, no = lmmse_equalizer(y, h, s, whiten_interference=True)
    assert rel(xh, f["lmmse_w_x"]) < 1e-12
    assert rel(no, f["lmmse_w_no"]) < 1e-12

    xh, no = lmmse_equalizer(y, h, s, whiten_interference=False)
    assert rel(xh, f["lmmse_nw_x"]) < 1e-12
    assert rel(no, f["lmmse_nw_no"]) < 1e-12

    xh, no = zf_equalizer(y, h, s)
    assert rel(xh, f["zf_x"]) < 1e-12
    assert rel(no, f["zf_no"]) < 1e-12

    xh, no = mf_equalizer(y, h, s)
    assert rel(xh, f["mf_x"]) < 1e-12
    assert rel(no, f["mf_no"]) < 1e-12

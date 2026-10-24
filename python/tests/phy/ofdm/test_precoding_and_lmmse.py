"""Tests for `phy/ofdm/precoding`, `LMMSEChannelEstimator`, and
`tdl_freq_cov_mat` / `tdl_time_cov_mat` against Sionna 2.2.1."""

import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.mimo import StreamManagement
from sionna_rs.phy.ofdm import (
    CBFPrecodedChannel,
    EyePrecodedChannel,
    LMMSEChannelEstimator,
    PilotPattern,
    RZFPrecodedChannel,
    RZFPrecoder,
    ResourceGrid,
    tdl_freq_cov_mat,
    tdl_time_cov_mat,
)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_ofdm_precoding_matches_sionna(device):
    f = load("phy/ofdm/precoding_and_lmmse.npz")
    sm = StreamManagement(f["pc_assoc"], num_streams_per_tx=4)
    rg = ResourceGrid(
        num_ofdm_symbols=4,
        fft_size=12,
        subcarrier_spacing=30e3,
        num_tx=2,
        num_streams_per_tx=4,
        cyclic_prefix_length=4,
        num_guard_carriers=(1, 2),
        dc_null=True,
        dtype=torch.complex128,
        device=device,
    )

    x_rg = torch.from_numpy(f["pc_x"]).to(device)
    h_pc = torch.from_numpy(f["pc_h"]).to(device)
    h_hat_pc = torch.from_numpy(f["pc_h_hat"]).to(device)
    tx_power = torch.from_numpy(f["pc_tx_power"]).to(device)
    h_eye = torch.from_numpy(f["eye_h"]).to(device)

    rzf_p = RZFPrecoder(rg, sm, return_effective_channel=True).to(device)
    xp, heff_rzf = rzf_p(x_rg, h_pc, alpha=0.25)
    assert rel(xp, f["rzf_x"]) < 1e-12
    assert rel(heff_rzf, f["rzf_heff"]) < 1e-12

    rzf_ch = RZFPrecodedChannel(rg, sm).to(device)
    assert rel(rzf_ch(h_pc, tx_power, h_hat=h_hat_pc, alpha=0.25), f["rzf_ch_heff"]) < 1e-12

    cbf_ch = CBFPrecodedChannel(rg, sm).to(device)
    assert rel(cbf_ch(h_pc, tx_power, h_hat=h_hat_pc), f["cbf_ch_heff"]) < 1e-12

    eye_ch = EyePrecodedChannel(rg, sm).to(device)
    assert rel(eye_ch(h_eye, tx_power), f["eye_ch_heff"]) < 1e-12


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_tdl_cov_mats_match_sionna(device):
    f = load("phy/ofdm/precoding_and_lmmse.npz")
    assert rel(tdl_freq_cov_mat("A", 30e3, 8, 100e-9, dtype=torch.complex128, device=device), f["cov_f_a"]) < 1e-12
    assert rel(tdl_freq_cov_mat("D", 30e3, 8, 100e-9, dtype=torch.complex128, device=device), f["cov_f_d"]) < 1e-12
    assert rel(tdl_time_cov_mat("A", 10.0, 3.5e9, 35.7e-6, 8, dtype=torch.complex128, device=device), f["cov_t_a"]) < 1e-12
    assert rel(tdl_time_cov_mat("D", 10.0, 3.5e9, 35.7e-6, 8, dtype=torch.complex128, device=device), f["cov_t_d"]) < 1e-12


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_lmmse_channel_estimator_matches_sionna(device):
    f = load("phy/ofdm/precoding_and_lmmse.npz")
    pp = PilotPattern(
        f["ce_pilot_mask"], f["ce_pilots"], normalize=False, dtype=torch.complex128, device=device
    )
    rg = ResourceGrid(
        num_ofdm_symbols=8,
        fft_size=12,
        subcarrier_spacing=30e3,
        num_tx=2,
        num_streams_per_tx=2,
        cyclic_prefix_length=4,
        num_guard_carriers=(1, 2),
        dc_null=True,
        pilot_pattern=pp,
        dtype=torch.complex128,
        device=device,
    )
    y = torch.from_numpy(f["ce_y"]).to(device)
    no = torch.from_numpy(f["ce_no"]).to(device)
    cov_f = torch.from_numpy(f["cov_f_a"]).to(device)
    cov_t = torch.from_numpy(f["cov_t_a"]).to(device)
    cov_s = torch.from_numpy(f["ce_cov_s"]).to(device)

    for order in ("t-f", "f-t", "f-t-s"):
        est = LMMSEChannelEstimator(
            rg,
            cov_mat_time=cov_t,
            cov_mat_freq=cov_f,
            cov_mat_space=cov_s if "s" in order else None,
            order=order,
        ).to(device)
        hh, ev = est(y, no)
        tag = order.replace("-", "_")
        assert rel(hh, f[f"lmmse_{tag}_h"]) < 1e-12, f"h_hat mismatch for order={order}"
        assert rel(ev, f[f"lmmse_{tag}_ev"]) < 1e-12, f"err_var mismatch for order={order}"

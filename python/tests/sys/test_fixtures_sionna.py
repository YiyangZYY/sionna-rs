"""Offline golden-vector tests for `sionna_rs.sys` against Sionna 2.2.1 (`fixtures/sys/core.npz`)."""

import numpy as np
import pytest
import torch
from conftest import gpu, load, rel

import sionna_rs.sys as rs_sys


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_eesm_matches_sionna_fixture(device):
    f = load("sys/core.npz")
    sinr = torch.from_numpy(f["sinr_eesm"]).to(device)
    mcs = torch.from_numpy(f["mcs_eesm"]).to(device)
    out = rs_sys.EESM(device=device)(sinr, mcs)
    assert rel(out, f["eesm_out"]) < 1e-5


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_link_adaptation_matches_sionna_fixture(device):
    f = load("sys/core.npz")
    phy_abs = rs_sys.PHYAbstraction(device=device)

    illa = rs_sys.InnerLoopLinkAdaptation(phy_abstraction=phy_abs, device=device)
    mcs_illa = illa(
        sinr_eff=torch.from_numpy(f["sinr_illa"]).to(device),
        num_allocated_re=torch.from_numpy(f["n_re_illa"]).to(device),
    )
    assert torch.equal(mcs_illa.cpu(), torch.from_numpy(f["illa_mcs"]))

    olla = rs_sys.OuterLoopLinkAdaptation(
        phy_abstraction=phy_abs, num_ut=6, batch_size=[4], device=device
    )
    n_re = torch.from_numpy(f["n_re_olla"]).to(device)
    mcs_1 = olla(
        num_allocated_re=n_re,
        sinr_eff=torch.from_numpy(f["sinr_olla_1"]).to(device),
        harq_feedback=torch.from_numpy(f["harq_olla_1"]).to(device),
    )
    mcs_2 = olla(
        num_allocated_re=n_re,
        sinr_eff=torch.from_numpy(f["sinr_olla_2"]).to(device),
        harq_feedback=torch.from_numpy(f["harq_olla_2"]).to(device),
    )
    assert torch.equal(mcs_1.cpu(), torch.from_numpy(f["olla_mcs_1"]))
    assert torch.equal(mcs_2.cpu(), torch.from_numpy(f["olla_mcs_2"]))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_phy_abstraction_matches_sionna_fixture(device):
    f = load("sys/core.npz")
    phy_abs = rs_sys.PHYAbstraction(device=device)
    _bits, _harq, sinr_eff, bler, tbler = phy_abs(
        torch.from_numpy(f["mcs_phy"]).to(device),
        sinr=torch.from_numpy(f["sinr_phy"]).to(device),
    )
    assert rel(sinr_eff, f["phy_sinr_eff"]) < 1e-5
    assert np.allclose(bler.cpu().numpy(), f["phy_bler"], atol=1e-5, rtol=1e-4)
    assert np.allclose(tbler.cpu().numpy(), f["phy_tbler"], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_pf_scheduler_matches_sionna_fixture(device):
    f = load("sys/core.npz")
    sched = rs_sys.PFSchedulerSUMIMO(
        num_ut=6, num_freq_res=12, num_ofdm_sym=7, batch_size=[4], device=device
    )
    out = sched(
        torch.from_numpy(f["rate_last"]).to(device),
        torch.from_numpy(f["rate_ach"]).to(device),
    )
    assert torch.equal(out.cpu(), torch.from_numpy(f["sched_out"]))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_power_control_matches_sionna_fixture(device):
    f = load("sys/core.npz")
    tx_ul = rs_sys.open_loop_uplink_power_control(
        torch.from_numpy(f["pl_ul"]).to(device),
        torch.from_numpy(f["n_rb_ul"]).to(device),
    )
    assert rel(tx_ul, f["tx_pow_ul"]) < 1e-5

    tx_dl, util_dl = rs_sys.downlink_fair_power_control(
        torch.from_numpy(f["pl_dl"]).to(device),
        torch.from_numpy(f["interf_dl"]).to(device),
        torch.from_numpy(f["n_re_dl"]).to(device),
        bs_max_power_dbm=40.0,
        fairness=1.0,
    )
    assert rel(tx_dl, f["tx_pow_dl"]) < 2e-3
    assert rel(util_dl, f["util_dl"]) < 2e-3

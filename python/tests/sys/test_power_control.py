"""Tests for `sionna_rs.sys.power_control`, verified directly against `sionna.sys`."""

import pytest
import torch

sionna_sys = pytest.importorskip("sionna.sys")

from sionna_rs.phy.utils import db_to_lin, dbm_to_watt
from sionna_rs.sys.power_control import (
    downlink_fair_power_control,
    open_loop_uplink_power_control,
)

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    ),
]
DTYPES = [
    (torch.float32, "single"),
    (torch.float64, "double"),
]


# ---------------------------------------------------------------------------
# open_loop_uplink_power_control


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,precision", DTYPES)
def test_open_loop_ul_matches_sionna_scalars(device, dtype, precision):
    g = torch.Generator(device="cpu").manual_seed(0)
    pathloss_db = (torch.rand(2, 3, 5, dtype=dtype, generator=g) * 50.0 + 70.0).to(device)
    pathloss = db_to_lin(pathloss_db, dtype=dtype, device=device)
    num_sc = torch.randint(0, 60, (2, 3, 5), generator=g).to(device)

    got = open_loop_uplink_power_control(
        pathloss,
        num_sc,
        alpha=0.8,
        p0_dbm=-85.0,
        ut_max_power_dbm=23.0,
        dtype=dtype,
    )
    ref = sionna_sys.open_loop_uplink_power_control(
        pathloss,
        num_sc,
        alpha=0.8,
        p0_dbm=-85.0,
        ut_max_power_dbm=23.0,
        precision=precision,
    )

    assert got.dtype == dtype
    assert got.device.type == device
    rtol = 1e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(got, ref, rtol=rtol, atol=0.0)


@pytest.mark.parametrize("device", DEVICES)
def test_open_loop_ul_matches_sionna_tensor_params(device):
    g = torch.Generator(device="cpu").manual_seed(1)
    shape = (4, 6)
    pathloss = db_to_lin(
        (torch.rand(shape, generator=g) * 60.0 + 75.0).to(device), dtype=torch.float32
    )
    num_sc = torch.randint(0, 100, shape, generator=g).to(device)
    alpha = (torch.rand(shape, generator=g) * 0.5 + 0.5).to(device)
    p0_dbm = (torch.rand(shape, generator=g) * 20.0 - 100.0).to(device)
    ut_max_dbm = (torch.rand(shape, generator=g) * 6.0 + 20.0).to(device)

    got = open_loop_uplink_power_control(
        pathloss, num_sc, alpha=alpha, p0_dbm=p0_dbm, ut_max_power_dbm=ut_max_dbm
    )
    ref = sionna_sys.open_loop_uplink_power_control(
        pathloss,
        num_sc,
        alpha=alpha,
        p0_dbm=p0_dbm,
        ut_max_power_dbm=ut_max_dbm,
        precision="single",
    )

    torch.testing.assert_close(got, ref, rtol=1e-5, atol=0.0)


@pytest.mark.parametrize("device", DEVICES)
def test_open_loop_ul_edge_cases(device):
    # Unscheduled user (0 subcarriers), non-multiple of 12 (13 -> 2 PRBs),
    # and power-limited user (huge pathloss -> capped at ut_max_power_dbm).
    pathloss_db = torch.tensor([100.0, 95.0, 180.0], device=device)
    pathloss = db_to_lin(pathloss_db, device=device)
    num_sc = torch.tensor([0, 13, 24], device=device)
    ut_max_dbm = 23.0

    got = open_loop_uplink_power_control(
        pathloss, num_sc, alpha=1.0, p0_dbm=-90.0, ut_max_power_dbm=ut_max_dbm
    )
    ref = sionna_sys.open_loop_uplink_power_control(
        pathloss,
        num_sc,
        alpha=1.0,
        p0_dbm=-90.0,
        ut_max_power_dbm=ut_max_dbm,
        precision="single",
    )

    assert got[0].item() == 0.0
    torch.testing.assert_close(
        got[2], dbm_to_watt(ut_max_dbm, device=device), rtol=1e-5, atol=0.0
    )
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=0.0)


def test_open_loop_ul_shape_mismatch_raises():
    with pytest.raises(ValueError, match="Inconsistent input shapes"):
        open_loop_uplink_power_control(torch.ones(2, 3), torch.ones(2, 4))


# ---------------------------------------------------------------------------
# downlink_fair_power_control


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,precision", DTYPES)
@pytest.mark.parametrize("fairness", [0.0, 1.0, 2.5])
@pytest.mark.parametrize("return_lagrangian", [False, True])
def test_downlink_fair_matches_sionna(device, dtype, precision, fairness, return_lagrangian):
    g = torch.Generator(device="cpu").manual_seed(10)
    pathloss_db = (torch.rand(2, 4, dtype=dtype, generator=g) * 30.0 + 80.0).to(device)
    pathloss = db_to_lin(pathloss_db, dtype=dtype, device=device)
    num_re = torch.randint(5, 50, (2, 4), generator=g).to(device)

    got = downlink_fair_power_control(
        pathloss,
        interference_plus_noise=1e-10,
        num_allocated_re=num_re,
        bs_max_power_dbm=46.0,
        guaranteed_power_ratio=0.3,
        fairness=fairness,
        return_lagrangian=return_lagrangian,
        dtype=dtype,
    )
    ref = sionna_sys.downlink_fair_power_control(
        pathloss,
        interference_plus_noise=1e-10,
        num_allocated_re=num_re,
        bs_max_power_dbm=46.0,
        guaranteed_power_ratio=0.3,
        fairness=fairness,
        return_lagrangian=return_lagrangian,
        precision=precision,
    )

    assert len(got) == (3 if return_lagrangian else 2)
    # Sionna's batched bisection stops at default eps_x=1e-5, eps_y=1e-4, whereas
    # the fused Rust/CUDA solver converges each batch element independently to eps_x.
    rtol = 1e-3
    atol = 1e-4
    for g_t, r_t in zip(got, ref):
        assert g_t.dtype == dtype
        assert g_t.device.type == device
        torch.testing.assert_close(g_t, r_t, rtol=rtol, atol=atol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("guaranteed_power_ratio", [0.0, 1.0])
def test_downlink_fair_boundary_ratios(device, guaranteed_power_ratio):
    g = torch.Generator(device="cpu").manual_seed(20)
    pathloss = db_to_lin(
        (torch.rand(3, 5, generator=g) * 30.0 + 80.0).to(device), dtype=torch.float32
    )
    i_plus_n = (torch.rand(3, 5, generator=g) * 1e-10 + 1e-11).to(device)
    bs_max_dbm = torch.tensor([40.0, 46.0, 52.0], device=device)

    got_p, got_u, got_mu = downlink_fair_power_control(
        pathloss,
        interference_plus_noise=i_plus_n,
        num_allocated_re=12,
        bs_max_power_dbm=bs_max_dbm,
        guaranteed_power_ratio=guaranteed_power_ratio,
        fairness=0.0,
        return_lagrangian=True,
    )
    ref_p, ref_u, ref_mu = sionna_sys.downlink_fair_power_control(
        pathloss,
        interference_plus_noise=i_plus_n,
        num_allocated_re=12,
        bs_max_power_dbm=bs_max_dbm,
        guaranteed_power_ratio=guaranteed_power_ratio,
        fairness=0.0,
        return_lagrangian=True,
        precision="single",
    )

    torch.testing.assert_close(got_p, ref_p, rtol=1e-3, atol=2e-4)
    torch.testing.assert_close(got_u, ref_u, rtol=1e-3, atol=5e-4)
    if guaranteed_power_ratio < 1.0:
        torch.testing.assert_close(got_mu, ref_mu, rtol=1e-3, atol=2e-4)

    if guaranteed_power_ratio == 1.0:
        expected_uniform = dbm_to_watt(bs_max_dbm, device=device).unsqueeze(-1) / 5.0
        torch.testing.assert_close(got_p, expected_uniform.expand_as(got_p), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_downlink_fair_unscheduled_users_and_empty_batch(device):
    # Batch 0 has one unscheduled user; batch 1 has NO scheduled users at all.
    pathloss = torch.tensor(
        [[1.0, 1.5, 2.0], [1.0, 1.5, 2.0]], dtype=torch.float32, device=device
    )
    num_re = torch.tensor(
        [[10, 0, 20], [0, 0, 0]], dtype=torch.float32, device=device
    )

    got_p, got_u = downlink_fair_power_control(
        pathloss,
        interference_plus_noise=1.0,
        num_allocated_re=num_re,
        bs_max_power_dbm=30.0,
        guaranteed_power_ratio=0.2,
        fairness=1.0,
    )
    ref_p, ref_u = sionna_sys.downlink_fair_power_control(
        pathloss,
        interference_plus_noise=1.0,
        num_allocated_re=num_re,
        bs_max_power_dbm=30.0,
        guaranteed_power_ratio=0.2,
        fairness=1.0,
        precision="single",
    )

    assert got_p[0, 1].item() == 0.0
    assert (got_p[1] == 0.0).all()
    assert (got_u[1] == 0.0).all()
    torch.testing.assert_close(got_p, ref_p, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(got_u, ref_u, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_downlink_fair_analytical_waterfilling(device):
    # Analytical check matching Sionna's reference test:
    # cq = [1, 5/6, 2/3], max_power = 1 W, guaranteed floor = 0.05 W -> mu^-1 = 1.45
    pathloss = torch.tensor([[1.0, 1.2, 1.5]], dtype=torch.float64, device=device)
    num_re = torch.tensor([[1.0, 2.0, 4.0]], dtype=torch.float64, device=device)

    tx_power, utility, mu_inv = downlink_fair_power_control(
        pathloss,
        interference_plus_noise=1.0,
        num_allocated_re=num_re,
        bs_max_power_dbm=30.0,
        guaranteed_power_ratio=0.15,
        fairness=0.0,
        return_lagrangian=True,
        dtype=torch.float64,
        eps_x=1e-8,
        eps_y=1e-8,
    )

    expected_p = torch.tensor([[0.45, 0.50, 0.05]], dtype=torch.float64, device=device)
    expected_mu = torch.tensor([1.45], dtype=torch.float64, device=device)
    expected_u = num_re * torch.log1p(expected_p / num_re / pathloss)

    torch.testing.assert_close(tx_power, expected_p, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(mu_inv, expected_mu, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(utility, expected_u, rtol=1e-6, atol=1e-6)


def test_downlink_fair_validation_errors():
    pl = torch.ones(2, 3)
    with pytest.raises(ValueError, match="fairness"):
        downlink_fair_power_control(pl, 1.0, 1, fairness=-0.1)
    with pytest.raises(ValueError, match="guaranteed_power_ratio"):
        downlink_fair_power_control(pl, 1.0, 1, guaranteed_power_ratio=-0.01)
    with pytest.raises(ValueError, match="guaranteed_power_ratio"):
        downlink_fair_power_control(pl, 1.0, 1, guaranteed_power_ratio=1.5)
    with pytest.raises(ValueError, match="guaranteed_power_ratio"):
        downlink_fair_power_control(
            pl, 1.0, 1, guaranteed_power_ratio=torch.tensor([0.5, 1.2])
        )

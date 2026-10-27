"""Tests for `phy/utils` metrics, conversions, linalg and numerics against Sionna 2.2.1."""

import numpy as np
import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.ofdm import ResourceGrid
from sionna_rs.phy.utils import (
    bisection_method,
    compute_ber,
    compute_bler,
    compute_ser,
    count_block_errors,
    count_errors,
    db_to_lin,
    dbm_to_watt,
    ebnodb2no,
    expand_bound,
    hard_decisions,
    inv_cholesky,
    lin_to_db,
    matrix_pinv,
    sample_bernoulli,
    watt_to_dbm,
)

F64 = dict(dtype=torch.float64)
C128 = dict(dtype=torch.complex128)


@pytest.fixture(scope="module")
def f():
    return load("phy/utils/metrics_misc.npz")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_metrics_match_sionna(f, device):
    b, b_hat = (torch.from_numpy(f[k]).to(device) for k in ("b", "b_hat"))
    assert rel(compute_ber(b, b_hat), f["ber"]) == 0
    assert rel(compute_bler(b, b_hat), f["bler"]) == 0
    assert rel(compute_ser(b, b_hat), f["ber"]) == 0
    assert int(count_errors(b, b_hat)) == int(f["n_bit_errors"])
    assert int(count_block_errors(b, b_hat)) == int(f["n_block_errors"])
    # An integer estimate is cast to the reference's dtype before comparing.
    assert rel(compute_ber(b, b_hat.to(torch.int32)), f["ber"]) == 0


def test_metrics_reject_bad_inputs():
    b = torch.zeros(2, 4)
    with pytest.raises(ValueError, match="same shape"):
        compute_ber(b, torch.zeros(2, 5))
    with pytest.raises(ValueError, match="not be empty"):
        count_errors(torch.zeros(0), torch.zeros(0))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_conversions_match_sionna(f, device):
    x = torch.from_numpy(f["x"]).to(device)
    assert rel(lin_to_db(x, **F64), f["lin_to_db"]) < 1e-15
    assert rel(db_to_lin(x, **F64), f["db_to_lin"]) < 1e-15
    assert rel(watt_to_dbm(x, **F64), f["watt_to_dbm"]) < 1e-15
    assert rel(dbm_to_watt(x, **F64), f["dbm_to_watt"]) < 1e-15
    assert rel(hard_decisions(torch.from_numpy(f["llr"]).to(device)), f["hard"]) == 0
    # Round trips, and a plain float works like a tensor.
    assert rel(db_to_lin(lin_to_db(x, **F64), **F64), f["x"]) < 1e-14
    assert float(lin_to_db(100.0, **F64)) == 20.0
    assert lin_to_db(1.0).dtype == torch.float32


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_ebnodb2no_matches_sionna(f, device):
    ebno = torch.from_numpy(f["ebno"]).to(device)
    assert rel(ebnodb2no(ebno, 4, 0.5, **F64), f["no_plain"]) < 1e-15
    assert rel(ebnodb2no(ebno, 2, 1.0, **F64), f["no_qpsk"]) < 1e-15
    rg = ResourceGrid(14, 64, 30e3, num_streams_per_tx=2, cyclic_prefix_length=6,
                      num_guard_carriers=(3, 4), dc_null=True, pilot_pattern="kronecker",
                      pilot_ofdm_symbol_indices=(2, 11), **C128, device=device)
    assert rel(ebnodb2no(ebno, 6, 0.75, resource_grid=rg, **F64), f["no_rg"]) < 1e-14


def test_ebnodb2no_checks_its_arguments():
    with pytest.raises(TypeError, match="num_bits_per_symbol"):
        ebnodb2no(0.0, 2.5, 0.5)
    with pytest.raises(ValueError, match="num_bits_per_symbol"):
        ebnodb2no(0.0, 0, 0.5)
    with pytest.raises(ValueError, match="coderate"):
        ebnodb2no(0.0, 2, 1.5)
    with pytest.raises(TypeError, match="coderate"):
        ebnodb2no(0.0, 2, "half")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_linalg_matches_sionna(f, device):
    a, tall = (torch.from_numpy(f[k]).to(device) for k in ("a", "tall"))
    l_inv = inv_cholesky(a)
    assert rel(l_inv, f["inv_cholesky"]) < 1e-12
    assert rel(matrix_pinv(tall), f["matrix_pinv"]) < 1e-12
    eye = torch.eye(5, **C128, device=device)
    assert float((l_inv @ a @ l_inv.mH - eye).abs().max()) < 1e-12  # whitens a
    eye3 = torch.eye(3, **C128, device=device)
    assert float((matrix_pinv(tall) @ tall - eye3).abs().max()) < 1e-12


def test_bisection_and_regula_falsi_match_sionna(f):
    def func(x):
        return 4.0 - torch.exp(x)

    left, right = (torch.from_numpy(f[k]) for k in ("root_left", "root_right"))
    x_b, f_b = bisection_method(func, left, right)
    x_r, f_r = bisection_method(func, left, right, regula_falsi=True)
    assert rel(x_b, f["root_bisect"]) < 1e-12
    assert rel(f_b, f["root_bisect_f"]) < 1e-10
    assert rel(x_r, f["root_falsi"]) < 1e-12
    assert rel(f_r, f["root_falsi_f"]) < 1e-10
    # The bracket of the last entry excludes the root, so it had to be widened.
    assert np.log(4.0) > float(right[2])

    x, _, lo, hi = bisection_method(func, left, right, return_brackets=True)
    assert bool(((lo <= x) & (x <= hi)).all())


def test_expand_bound_moves_only_the_side_that_needs_it():
    def func(x):
        return 1.0 - x

    left = expand_bound(func, torch.tensor([5.0, -2.0], **F64), "left")
    assert float(left[0]) <= 1.0 and float(left[1]) == -2.0
    right = expand_bound(func, torch.tensor([-7.0, 3.0], **F64), "right")
    assert float(right[0]) >= 1.0 and float(right[1]) == 3.0

    with pytest.raises(ValueError, match="side"):
        expand_bound(func, torch.zeros(1, **F64), "up")
    with pytest.raises(ValueError, match="step_expand"):
        expand_bound(func, torch.zeros(1, **F64), "left", step_expand=1.0)
    with pytest.raises(RuntimeError, match="cannot be bracketed"):
        expand_bound(lambda x: -torch.ones_like(x), torch.zeros(1, **F64), "left", max_n_iter=3)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_sample_bernoulli_has_the_requested_rate(device):
    g = torch.Generator(device=device).manual_seed(7)
    s = sample_bernoulli((400, 500), 0.3, device=device, generator=g)
    assert s.shape == (400, 500) and s.dtype == torch.bool
    assert abs(float(s.double().mean()) - 0.3) < 0.005

    # A per-column probability broadcasts over the samples.
    p = torch.tensor([0.0, 0.25, 1.0], device=device)
    s = sample_bernoulli((20000, 3), p, device=device, generator=g)
    rates = s.double().mean(dim=0)
    assert float(rates[0]) == 0.0 and float(rates[2]) == 1.0
    assert abs(float(rates[1]) - 0.25) < 0.02

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        sample_bernoulli((4,), 1.5)

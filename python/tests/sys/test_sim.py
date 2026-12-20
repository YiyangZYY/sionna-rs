"""Tests for the macro-fused multi-slot SYS engine (`sionna_rs.sys.simulate_slots`)."""

import pytest
import torch
from conftest import gpu

import sionna_rs.sys as rs_sys


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_simulate_slots_basic_invariants(device):
    torch.manual_seed(7)
    batch, n_slots, n_sym, n_freq, n_ut = 4, 25, 14, 12, 6
    pl = (10.0 ** (-8.5 - 1.5 * torch.rand(batch, n_slots, n_ut, device=device)))
    interf = torch.full((batch, n_slots, n_ut), 1e-11, device=device)
    rate_ach = torch.rand(batch, n_slots, n_sym, n_freq, n_ut, device=device) * 4.0 + 0.5

    phy = rs_sys.PHYAbstraction(device="cpu")
    out = rs_sys.simulate_slots(
        pl,
        interf,
        rate_ach,
        phy_abstraction=phy,
        bs_max_power_dbm=40.0,
        fairness=1.0,
        seed=123,
    )

    assert out["mcs"].shape == (batch, n_slots, n_ut)
    assert out["mcs"].device.type == torch.device(device).type

    # Every RE in every slot is allocated to exactly one UT.
    assert torch.all(out["num_allocated_re"].sum(dim=-1) == n_sym * n_freq)

    # Total BS power per slot matches P_max = 10^((40 - 30)/10) = 10 W.
    p_sum = out["tx_power"].sum(dim=-1)
    assert torch.allclose(p_sum, torch.full_like(p_sum, 10.0), rtol=1e-2)

    # Decoded bits are strictly positive iff HARQ == 1 and allocated RE > 0.
    ack = out["harq"] == 1
    assert torch.all(out["num_decoded_bits"][ack] > 0)
    assert torch.all(out["num_decoded_bits"][~ack] == 0)

    # Deterministic across repeated calls with the same seed.
    out2 = rs_sys.simulate_slots(
        pl,
        interf,
        rate_ach,
        phy_abstraction=phy,
        bs_max_power_dbm=40.0,
        fairness=1.0,
        seed=123,
    )
    for k in out:
        assert torch.equal(out[k], out2[k])

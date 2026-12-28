"""Tests for the UMi and RMa scenarios against Sionna 2.2.1.

The fixture topology gives the LoS states and the indoor depths, and neither
scenario draws an environment height, so all of these arrays are
deterministic. The RMa car penetration loss is random and is tested by its
moments.
"""

import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.channel.tr38901 import LSPGenerator, PanelArray, RMaScenario, UMiScenario

F64 = dict(dtype=torch.float64)
PARAMS = ("rTau", "zeta", "cASD", "cASA", "cZSA", "cDS", "muXPR", "sigmaXPR",
          "CPhiNLoS", "CThetaNLoS", "muDS", "sigmaDS", "muASD", "muASA", "muZSA",
          "sigmaSF", "muK", "sigmaK", "sigmaZSD", "corrDistDS", "corrDistSF")
SCENARIO_ARRAYS = ("distance_2d", "distance_3d", "distance_2d_out", "distance_3d_in",
                   "lsp_log_mean", "lsp_log_std", "zod_offset", "basic_pathloss",
                   "los_probability")
# Repeated exactly as tools/fixtures/phy/channel/tr38901/umi_rma_scenario.py sets them.
IN_STATE = [[False, True, False, True, False], [True, False, True, False, False]]
LOS = [[[True, False, True, False, True]] * 3 + [[False, True, False, True, True]]] * 2


@pytest.fixture(scope="module")
def f():
    return load("phy/channel/tr38901/umi_rma_scenario.npz")


def array(carrier_frequency, device):
    return PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                      polarization_type="V", antenna_pattern="omni",
                      carrier_frequency=carrier_frequency, dtype=torch.complex128,
                      device=device)


def set_topology(scenario, f, prefix, device, **extra):
    ut_loc = torch.from_numpy(f[f"{prefix}_ut_loc"]).to(device)
    bs_loc = torch.from_numpy(f[f"{prefix}_bs_loc"]).to(device)
    batch_size, num_ut = ut_loc.shape[:2]
    num_bs = bs_loc.shape[1]
    scenario.set_topology(
        ut_loc=ut_loc, bs_loc=bs_loc,
        ut_orientations=torch.zeros(batch_size, num_ut, 3, **F64, device=device),
        bs_orientations=torch.zeros(batch_size, num_bs, 3, **F64, device=device),
        ut_velocities=torch.zeros(batch_size, num_ut, 3, **F64, device=device),
        in_state=torch.tensor(IN_STATE, device=device), los=torch.tensor(LOS, device=device),
        distance_2d_in=torch.from_numpy(f[f"{prefix}_distance_2d_in"]).to(device), **extra,
    )
    return scenario


def umi(f, carrier_frequency=3.5e9, o2i_model="low", device="cpu", **kwargs):
    a = array(carrier_frequency, device)
    scenario = UMiScenario(carrier_frequency, o2i_model, a, a, "uplink",
                           dtype=torch.float64, device=device, **kwargs)
    return set_topology(scenario, f, "umi", device)


def rma(f, carrier_frequency=3.5e9, device="cpu", width=20.0, height=5.0, extra=None,
        **kwargs):
    a = array(carrier_frequency, device)
    scenario = RMaScenario(carrier_frequency, a, a, "downlink", average_street_width=width,
                           average_building_height=height, dtype=torch.float64,
                           device=device, **kwargs)
    return set_topology(scenario, f, "rma", device, **(extra or {}))


def check(scenario, f, prefix):
    for name in SCENARIO_ARRAYS:
        assert rel(getattr(scenario, name), f[f"{prefix}_{name}"]) < 1e-13, name
    for name in PARAMS:
        assert rel(scenario.get_param(name), f[f"{prefix}_param_{name}"]) < 1e-14, name


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_umi_matches_sionna(f, device):
    check(umi(f, device=device), f, "umi")
    check(umi(f, carrier_frequency=28e9, o2i_model="high", device=device), f, "umi_mm")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_umi_with_wraparound_matches_sionna(f, device):
    """Per-UT virtual BS positions set the distances and LoS angles."""
    a = array(3.5e9, device)
    scenario = UMiScenario(3.5e9, "low", a, a, "uplink", dtype=torch.float64, device=device)
    virtual = torch.from_numpy(f["umi_wrap_bs_virtual_loc"]).to(device)
    set_topology(scenario, f, "umi", device, bs_virtual_loc=virtual)
    check(scenario, f, "umi_wrap")
    for name in ("los_aoa", "los_aod", "los_zoa", "los_zod"):
        assert rel(getattr(scenario, name), f[f"umi_wrap_{name}"]) < 1e-13, name
    # Compare unchanged links bit for bit on the same backend. The fixture
    # may use a different floating-point reduction or square root.
    same = (virtual - scenario.bs_loc.unsqueeze(2)).abs().sum(-1) == 0
    plain = umi(f, device=device).distance_3d
    torch.testing.assert_close(plain, torch.from_numpy(f["umi_distance_3d"]).to(device),
                               rtol=1e-13, atol=0.)
    assert torch.equal(scenario.distance_3d[same], plain[same])
    assert not torch.allclose(scenario.distance_3d[~same], plain[~same], rtol=1e-13, atol=0.)


def test_umi_total_pathloss_matches_sionna(f):
    """Below 6 GHz UMi keeps the fixed 20 dB wall, so the total is deterministic."""
    lsp_generator = LSPGenerator(umi(f))
    lsp_generator.topology_updated()
    assert rel(lsp_generator.pathloss(), f["umi_pathloss"]) < 1e-14


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_rma_matches_sionna(f, device):
    check(rma(f, device=device), f, "rma")
    check(rma(f, carrier_frequency=28e9, device=device, width=35.0, height=12.0), f, "rma_mm")


def test_rma_in_car_state(f):
    """Every outdoor UT is in a car until told otherwise (Table 7.2-3)."""
    s = rma(f)
    assert torch.equal(s.in_car, torch.from_numpy(f["rma_in_car_default"]))
    assert torch.equal(s.in_car, ~s.indoor)

    # The default follows the indoor state.
    in_state = torch.tensor([[True] * 5, [False] * 5])
    s.set_topology(in_state=in_state, distance_2d_in=torch.zeros(2, 5, **F64))
    assert torch.equal(s.in_car, ~in_state)

    # An explicit mask is kept until given again.
    in_car = torch.tensor([[False] * 5, [True, False, True, False, True]])
    s.set_topology(in_car=in_car)
    s.set_topology(los=torch.tensor(LOS))
    assert torch.equal(s.in_car, in_car)

    with pytest.raises(ValueError, match="both indoor and in a car"):
        s.set_topology(in_car=torch.tensor([[True] * 5, [False] * 5]))
    with pytest.raises(TypeError, match="in_car"):
        s.set_topology(in_car=torch.zeros(2, 5))
    with pytest.raises(ValueError, match="in_car"):
        s.set_topology(in_car=torch.zeros(2, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="car_window_type"):
        RMaScenario(3.5e9, array(3.5e9, "cpu"), array(3.5e9, "cpu"), "downlink",
                    car_window_type="tinted")


@pytest.mark.parametrize("window, mean", [("ordinary", 9.0), ("metallized", 20.0)])
def test_rma_car_penetration_loss(f, window, mean):
    """Section 7.4.3.2: N(mean, 5 dB) per in-car UT, shared by its links."""
    g = torch.Generator().manual_seed(3)
    s = rma(f, car_window_type=window, generator=g)
    lsp_generator = LSPGenerator(s)
    lsp_generator.topology_updated()
    draws = torch.stack([lsp_generator._car_loss() for _ in range(4000)])
    in_car = s.in_car.unsqueeze(1).expand(-1, s.num_bs, -1)
    assert float(draws[:, ~in_car].abs().max()) == 0.0
    assert abs(float(draws[:, in_car].mean()) - mean) < 0.2
    assert abs(float(draws[:, in_car].std()) - 5.0) < 0.2
    # One draw per UT: every BS sees the same value.
    assert float((draws - draws[:, :, :1]).abs().max()) == 0.0

    # The total path loss adds it on top of the basic and O2I losses.
    pl = torch.stack([lsp_generator.pathloss() for _ in range(4000)]).mean(dim=0)
    outdoor = ~s.indoor.unsqueeze(1).expand_as(pl)
    expected = s.basic_pathloss + mean * in_car
    assert float((pl - expected)[outdoor].abs().max()) < 0.5

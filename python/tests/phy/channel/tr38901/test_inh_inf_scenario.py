"""Tests for the InH and InF scenarios against Sionna 2.2.1.

The fixture topology gives the LoS states, and neither scenario draws anything
when its topology is set, so all of these arrays are deterministic.
"""

import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.channel.tr38901 import (
    InF,
    InFScenario,
    InH,
    InHScenario,
    LSPGenerator,
    PanelArray,
    RaysGenerator,
)

F64 = dict(dtype=torch.float64)
PARAMS = ("rTau", "zeta", "cASD", "cASA", "cZSA", "cDS", "muXPR", "sigmaXPR",
          "CPhiNLoS", "CThetaNLoS", "corrDistDS", "corrDistSF")
INH_PARAMS = PARAMS + ("muDS", "sigmaDS", "muASD", "muASA", "muZSA", "sigmaSF", "muK", "sigmaK")
SCENARIO_ARRAYS = ("distance_2d", "distance_3d", "distance_2d_in", "distance_2d_out",
                   "distance_3d_in", "lsp_log_mean", "lsp_log_std", "zod_offset",
                   "basic_pathloss", "los_probability", "ut_spatial_region_ids")
# Repeated exactly as tools/fixtures/phy/channel/tr38901/inh_inf_scenario.py sets them.
LOS = [[[True, False, True, False, True], [False, True, False, True, False]]] * 2
LOS_HH = [[[True] * 5] * 2] * 2
H_BS = {"inh": 3.0, "sl": 1.5, "dl": 1.5, "sh": 8.0, "dh": 8.0, "hh": 8.0}
CARRIERS = ((3.5e9, ""), (28e9, "_mm"))


@pytest.fixture(scope="module")
def f():
    return load("phy/channel/tr38901/inh_inf_scenario.npz")


def array(carrier_frequency, device="cpu"):
    return PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                      polarization_type="V", antenna_pattern="omni",
                      carrier_frequency=carrier_frequency, dtype=torch.complex128,
                      device=device)


def topology(f, h_bs, device="cpu"):
    xy_bs, xy_ut, h_ut = (torch.from_numpy(f[k]).to(device) for k in ("xy_bs", "xy_ut", "h_ut"))
    batch_size, num_ut = h_ut.shape
    ut_loc = torch.cat([xy_ut, h_ut.unsqueeze(-1)], dim=-1)
    bs_loc = torch.cat([xy_bs, torch.full((len(xy_bs), 1), h_bs, **F64, device=device)], dim=-1)
    bs_loc = bs_loc.expand(batch_size, -1, -1)
    return dict(
        ut_loc=ut_loc, bs_loc=bs_loc,
        ut_orientations=torch.zeros(batch_size, num_ut, 3, **F64, device=device),
        bs_orientations=torch.zeros(batch_size, bs_loc.shape[1], 3, **F64, device=device),
        ut_velocities=torch.zeros(batch_size, num_ut, 3, **F64, device=device),
        in_state=torch.ones(batch_size, num_ut, dtype=torch.bool, device=device),
    )


def inh(f, fc, variant, device="cpu", **kwargs):
    s = InHScenario(fc, variant, array(fc, device), array(fc, device), "downlink",
                    dtype=torch.float64, device=device, **kwargs)
    s.set_topology(**topology(f, H_BS["inh"], device), los=torch.tensor(LOS, device=device))
    return s


def inf(f, fc, sub, device="cpu", **kwargs):
    s = InFScenario(fc, sub.upper(), array(fc, device), array(fc, device), "uplink",
                    dtype=torch.float64, device=device, **kwargs)
    los = LOS_HH if sub == "hh" else LOS
    s.set_topology(**topology(f, H_BS[sub], device), los=torch.tensor(los, device=device))
    return s


def check(scenario, f, prefix, params):
    for name in SCENARIO_ARRAYS:
        assert rel(getattr(scenario, name), f[f"{prefix}_{name}"]) < 1e-13, name
    assert torch.equal(scenario.los.cpu(), torch.from_numpy(f[f"{prefix}_los"]))
    for name in params:
        assert rel(scenario.get_param(name), f[f"{prefix}_param_{name}"]) < 1e-14, name


@pytest.mark.parametrize("variant", ["open", "mixed"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_inh_matches_sionna(f, variant, device):
    for fc, tag in CARRIERS:
        check(inh(f, fc, variant, device), f, f"inh_{variant}{tag}", INH_PARAMS)


@pytest.mark.parametrize("sub", ["sl", "dl", "sh", "dh", "hh"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_inf_matches_sionna(f, sub, device):
    for fc, tag in CARRIERS:
        check(inf(f, fc, sub, device), f, f"inf_{sub}{tag}", PARAMS)


def test_inf_custom_hall_and_clutter_match_sionna(f):
    s = inf(f, 28e9, "dh", hall_dimensions=(80.0, 50.0, 6.0), clutter_density=0.4,
            clutter_size=3.0, clutter_height=4.0)
    check(s, f, "inf_custom", PARAMS)
    assert float(s.los_state_correlation_distance) == 1.5


@pytest.mark.parametrize("prefix", ["inh_open", "inf_dh"])
def test_lsp_correlations_cluster_mask_and_pathloss_match_sionna(f, prefix):
    """Indoor scenarios never take the O2I column, which these all depend on."""
    s = inh(f, 3.5e9, "open") if prefix == "inh_open" else inf(f, 3.5e9, "dh")
    lsp_generator = LSPGenerator(s)
    lsp_generator.topology_updated()
    assert rel(lsp_generator._cross_lsp_sqrt, f[f"{prefix}_cross_lsp_sqrt"]) < 1e-12
    assert rel(lsp_generator._spatial_lsp_sqrt, f[f"{prefix}_spatial_lsp_sqrt"]) < 1e-12
    # No O2I penetration indoors, so the total path loss is the basic one.
    assert rel(lsp_generator.pathloss(), f[f"{prefix}_pathloss"]) < 1e-14
    rays_generator = RaysGenerator(s)
    rays_generator.topology_updated()
    assert rel(rays_generator._cluster_mask, f[f"{prefix}_cluster_mask"]) == 0


def test_indoor_scenarios_check_their_arguments(f):
    fc = 3.5e9
    with pytest.raises(ValueError, match="indoor_scenario"):
        InHScenario(fc, "cubicle", array(fc), array(fc), "downlink")
    with pytest.raises(ValueError, match="factory_scenario"):
        InFScenario(fc, "XL", array(fc), array(fc), "downlink")
    assert InFScenario(fc, "InF-sh", array(fc), array(fc), "downlink").factory_scenario == "sh"

    s = inh(f, fc, "open")
    with pytest.raises(ValueError, match="must be indoor"):
        s.set_topology(in_state=torch.zeros(2, 5, dtype=torch.bool))
    with pytest.raises(ValueError, match="distance_2d_in"):
        s.set_topology(distance_2d_in=torch.zeros(2, 5, **F64))

    hh = inf(f, fc, "hh")
    with pytest.raises(ValueError, match="LoS-only"):
        hh.set_topology(los=False)
    with pytest.raises(ValueError, match="LoS-only"):
        hh.set_topology(los=torch.tensor(LOS))
    # Random LoS states are always LoS in HH.
    hh.set_topology(los="random")
    assert bool(hh.los.all())


@pytest.mark.parametrize("model", ["inh", "inf"])
@pytest.mark.parametrize("direction", ["downlink", "uplink"])
def test_indoor_channels_carry_unit_power(f, model, direction):
    """With path loss and shadow fading off, each link averages unit power."""
    fc = 28e9
    g = torch.Generator().manual_seed(6)
    common = dict(enable_pathloss=False, enable_shadow_fading=False, dtype=torch.float64,
                  generator=g, always_generate_lsp=True)
    if model == "inh":
        channel = InH(fc, array(fc), array(fc), direction, "mixed", **common)
    else:
        channel = InF(fc, array(fc), array(fc), direction, "DL", **common)
    channel.set_topology(**topology(f, H_BS["inh" if model == "inh" else "dl"]))
    power = torch.stack([(channel(None, 1, 1e3)[0].abs() ** 2).sum(dim=5)
                         for _ in range(150)]).mean()
    assert abs(float(power) - 1.0) < 0.05

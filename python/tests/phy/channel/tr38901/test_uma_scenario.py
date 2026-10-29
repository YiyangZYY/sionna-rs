"""Tests for the UMa scenario against Sionna 2.2.1.

The fixture topology gives the LoS states and the indoor depths, and keeps
every UT below 13 m, so the effective environment height is pinned to 1 m and
all of these arrays are deterministic.
"""

import math

import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.channel.tr38901 import LSPGenerator, PanelArray, RaysGenerator, UMaScenario

F64 = dict(dtype=torch.float64)
CARRIER_FREQUENCY = 3.5e9
PARAMS = ("rTau", "zeta", "cASD", "cASA", "cZSA", "cDS", "muXPR", "sigmaXPR",
          "CPhiNLoS", "CThetaNLoS", "muDS", "sigmaDS", "muASD", "muASA", "muZSA",
          "sigmaSF", "muK", "sigmaK", "corrDistDS", "corrDistSF")


@pytest.fixture(scope="module")
def f():
    return load("phy/channel/tr38901/uma_scenario.npz")


def build(f, carrier_frequency=CARRIER_FREQUENCY, o2i_model="low", device="cpu",
          direction="uplink", **kwargs):
    """The fixture's scenario on `device`, with its topology already set."""
    array = PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                       polarization_type="V", antenna_pattern="omni",
                       carrier_frequency=carrier_frequency, dtype=torch.complex128,
                       device=device)
    scenario = UMaScenario(carrier_frequency, o2i_model, array, array, direction,
                           dtype=torch.float64, device=device, **kwargs)
    ut_loc = torch.from_numpy(f["ut_loc"]).to(device)
    bs_loc = torch.from_numpy(f["bs_loc"]).to(device)
    batch_size, num_ut = ut_loc.shape[:2]
    num_bs = bs_loc.shape[1]
    scenario.set_topology(
        ut_loc=ut_loc, bs_loc=bs_loc,
        ut_orientations=torch.zeros(batch_size, num_ut, 3, **F64, device=device),
        bs_orientations=torch.zeros(batch_size, num_bs, 3, **F64, device=device),
        ut_velocities=torch.zeros(batch_size, num_ut, 3, **F64, device=device),
        in_state=_in_state(device), los=_los(device),
        distance_2d_in=_distance_2d_in(device),
    )
    return scenario


# The fixture stores the derived arrays, not these inputs, so they are repeated
# here exactly as `tools/fixtures/phy/channel/tr38901/uma_scenario.py` sets them.
def _in_state(device):
    return torch.tensor([[False, True, False, True, False],
                         [True, False, True, False, False]], device=device)


def _distance_2d_in(device):
    return torch.tensor([[0.0, 12.5, 0.0, 3.25, 0.0], [21.0, 0.0, 7.75, 0.0, 0.0]],
                        **F64, device=device)


def _los(device):
    return torch.tensor([[[True, False, True, False, True]] * 3
                         + [[False, True, False, True, True]]] * 2, device=device)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_geometry_matches_sionna(f, device):
    s = build(f, device=device)
    for name in ("distance_2d", "distance_3d", "distance_2d_in", "distance_2d_out",
                 "distance_3d_in", "distance_3d_out", "matrix_ut_distance_2d",
                 "los_aod", "los_aoa", "los_zod", "los_zoa"):
        assert rel(getattr(s, name), f[name]) < 1e-14, name
    # The first three sectors sit at one site, the fourth on its own.
    assert s.bs_site_representatives.cpu().tolist() == f["bs_site_representatives"].tolist()
    # An indoor link has no deterministic LoS component, but keeps its outdoor one.
    assert torch.equal(s.los.cpu(), torch.from_numpy(f["los"]))
    assert torch.equal(s.outdoor_los.cpu(), _los(device).cpu())


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_lsp_moments_and_pathloss_match_sionna(f, device):
    s = build(f, device=device)
    assert rel(s.lsp_log_mean, f["lsp_log_mean"]) < 1e-14
    assert rel(s.lsp_log_std, f["lsp_log_std"]) < 1e-14
    assert rel(s.zod_offset, f["zod_offset"]) < 1e-14
    assert rel(s.basic_pathloss, f["basic_pathloss"]) < 1e-14
    assert rel(s.los_probability, f["los_probability"]) < 1e-14


def test_link_parameters_match_sionna(f):
    s = build(f)
    for name in PARAMS:
        assert rel(s.get_param(name), f[f"param_{name}"]) < 1e-14, name


def test_millimetre_wave_scenario_matches_sionna(f):
    s = build(f, carrier_frequency=28e9, o2i_model="high", direction="downlink")
    for name in ("lsp_log_mean", "lsp_log_std", "zod_offset", "basic_pathloss"):
        assert rel(getattr(s, name), f[f"mm_{name}"]) < 1e-14, name
    for name in PARAMS:
        assert rel(s.get_param(name), f[f"mm_param_{name}"]) < 1e-14, name


def test_lsp_correlation_factors_and_cluster_mask_match_sionna(f):
    s = build(f)
    lsp_generator = LSPGenerator(s)
    lsp_generator.topology_updated()
    assert rel(lsp_generator._cross_lsp_sqrt, f["cross_lsp_sqrt"]) < 1e-12
    assert rel(lsp_generator._spatial_lsp_sqrt, f["spatial_lsp_sqrt"]) < 1e-12

    rays_generator = RaysGenerator(s)
    rays_generator.topology_updated()
    assert rel(rays_generator._cluster_mask, f["cluster_mask"]) == 0


def test_o2i_and_total_pathloss_match_sionna(f):
    """Below 6 GHz UMa keeps the fixed 20 dB wall of Table 7.4.3-3."""
    s = build(f)
    lsp_generator = LSPGenerator(s)
    lsp_generator.topology_updated()
    assert rel(lsp_generator._o2i_loss(), f["o2i_loss"]) < 1e-14
    assert rel(lsp_generator.pathloss(), f["pathloss"]) < 1e-14
    # The high-loss model is the same one below 6 GHz.
    high = LSPGenerator(build(f, o2i_model="high"))
    high.topology_updated()
    assert rel(high._o2i_loss(), f["o2i_loss"]) < 1e-14


def test_modern_o2i_wall_loss_follows_the_material_mix():
    """Above 6 GHz the wall loss comes from Table 7.4.3-1 instead."""
    f_ghz = 28.0
    for o2i_model, materials, std in (
        ("low", ((0.3, 2.0 + 0.2 * f_ghz), (0.7, 5.0 + 4.0 * f_ghz)), 4.4),
        ("high", ((0.7, 25.4 + 0.11 * f_ghz), (0.3, 5.0 + 4.0 * f_ghz)), 6.5),
    ):
        expected = 5.0 - 10.0 * math.log10(
            sum(share * 10.0 ** (-loss / 10.0) for share, loss in materials)
        )
        g = torch.Generator().manual_seed(7)
        s = build(load("phy/channel/tr38901/uma_scenario.npz"), carrier_frequency=28e9,
                  o2i_model=o2i_model, generator=g)
        lsp_generator = LSPGenerator(s)
        lsp_generator.topology_updated()
        indoor = s.indoor.unsqueeze(1)
        # The wall loss is the mean of many draws, since its random part is
        # zero-mean; the indoor propagation loss is 0.5 dB per metre.
        draws = torch.stack([lsp_generator._o2i_loss() for _ in range(4000)])
        loss = draws.mean(dim=0) - 0.5 * s.distance_2d_in
        assert abs(float(loss[indoor.expand_as(loss)].mean()) - expected) < 0.3
        assert float(loss[~indoor.expand_as(loss)].abs().max()) == 0.0
        spread = draws.std(dim=0)[indoor.expand_as(loss)]
        assert abs(float(spread.mean()) - std) < 0.3


def test_the_environment_height_is_drawn_for_a_tall_ut():
    """Above 13 m the path loss varies with the environment height draw."""
    f = load("phy/channel/tr38901/uma_scenario.npz")
    g = torch.Generator().manual_seed(11)
    array = PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                       polarization_type="V", antenna_pattern="omni",
                       carrier_frequency=CARRIER_FREQUENCY, dtype=torch.complex128)
    s = UMaScenario(CARRIER_FREQUENCY, "low", array, array, "uplink",
                    dtype=torch.float64, generator=g)
    ut_loc = torch.from_numpy(f["ut_loc"]).clone()
    ut_loc[..., 2] = 22.5  # Top floor, so the 1 m height is no longer certain.
    bs_loc = torch.from_numpy(f["bs_loc"])
    zeros = torch.zeros(ut_loc.shape[0], ut_loc.shape[1], 3, **F64)
    kwargs = dict(ut_loc=ut_loc, bs_loc=bs_loc, ut_orientations=zeros,
                  bs_orientations=torch.zeros(bs_loc.shape[0], bs_loc.shape[1], 3, **F64),
                  ut_velocities=zeros, in_state=_in_state("cpu"), los=_los("cpu"),
                  distance_2d_in=_distance_2d_in("cpu"))
    s.set_topology(**kwargs)
    seen = {float(s.basic_pathloss.sum())}
    for _ in range(20):
        s.set_topology(los=_los("cpu"))
        seen.add(float(s.basic_pathloss.sum()))
    assert len(seen) > 1
    # Every draw of h_e lies in {1} u {12, 15, 18, 21}, so the loss is bounded.
    assert max(seen) - min(seen) < 60.0


def test_the_scenario_checks_its_arguments(f):
    array = PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                       polarization_type="V", antenna_pattern="omni",
                       carrier_frequency=CARRIER_FREQUENCY, dtype=torch.complex128)
    with pytest.raises(ValueError, match="o2i_model"):
        UMaScenario(CARRIER_FREQUENCY, "medium", array, array, "uplink")
    with pytest.raises(ValueError, match="direction"):
        UMaScenario(CARRIER_FREQUENCY, "low", array, array, "sideways")
    with pytest.raises(ValueError, match="spec_version"):
        UMaScenario(CARRIER_FREQUENCY, "low", array, array, "uplink", spec_version="18.0")

    s = build(f)
    with pytest.raises(TypeError, match="in_state"):
        s.set_topology(in_state=torch.zeros(2, 5))
    with pytest.raises(ValueError, match="in_state"):
        s.set_topology(in_state=torch.zeros(2, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="los"):
        s.set_topology(los=torch.zeros(2, 2, dtype=torch.bool))
    with pytest.raises(ValueError, match="distance_2d_in"):
        s.set_topology(distance_2d_in=torch.zeros(2, 3, 4, 5, **F64))


def test_the_spec_version_changes_the_parameter_tables(f):
    old = build(f, spec_version="16.1")
    new = build(f)
    assert rel(old.get_param("cASD"), new.get_param("cASD").cpu().numpy()) > 0.1
    assert float(old.get_param("rTau").sub(new.get_param("rTau")).abs().max()) == 0.0

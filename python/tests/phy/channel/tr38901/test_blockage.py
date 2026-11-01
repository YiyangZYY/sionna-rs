"""Tests for blockage models A and B against Sionna 2.2.1.

Model A's blocking regions are random, so the fixture records the regions
Sionna drew; they are given to sionna-rs, and the losses must agree. The
region draws themselves are checked by their distributions. Model B is
deterministic.
"""

import math

import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.channel.tr38901 import (
    BlockageModelA,
    BlockageModelB,
    InFScenario,
    InHScenario,
    PanelArray,
    UMa,
    UMaScenario,
    UMiScenario,
)

F64 = dict(dtype=torch.float64)
CARRIER_FREQUENCY = 28e9
# Repeated exactly as tools/fixtures/phy/channel/tr38901/blockage.py sets them.
BS_LOC = [[[0.0, 0.0, 10.0], [120.0, 40.0, 10.0]]]
UT_LOC = [[[30.0, 10.0, 1.5], [60.0, -25.0, 1.5], [80.0, 45.0, 1.5], [35.0, 14.0, 1.5]]]
UT_ORIENTATIONS = [[[0.4, 0.1, 0.0], [-1.2, 0.0, 0.2], [2.5, -0.1, 0.0], [0.0, 0.0, 0.0]]]
IN_STATE = [[False, False, True, False]]
INH_BS_LOC = [[[10.0, 10.0, 3.0], [50.0, 30.0, 3.0]]]
INH_UT_LOC = [[[12.0, 14.0, 1.0], [30.0, 20.0, 1.5], [45.0, 8.0, 1.2], [14.0, 15.0, 1.0]]]
CENTERS = [[25.0, 8.33, 1.5], [62.0, -21.0, 1.2], [100.0, 42.5, 4.0]]
WIDTHS = [0.5, 4.8, 12.0]
HEIGHTS = [1.7, 1.4, 8.0]


@pytest.fixture(scope="module")
def f():
    return load("phy/channel/tr38901/blockage.npz")


def array(device="cpu"):
    return PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                      polarization_type="V", antenna_pattern="omni",
                      carrier_frequency=CARRIER_FREQUENCY, dtype=torch.complex128,
                      device=device)


def scenario(kind, device="cpu", generator=None, ut_loc=None, bs_loc=None):
    """The fixture's scenario with every link forced LoS; other UTs are outdoor."""
    common = dict(dtype=torch.float64, device=device, generator=generator)
    if kind == "inh":
        s = InHScenario(CARRIER_FREQUENCY, "open", array(device), array(device), "downlink",
                        **common)
        default_ut, default_bs = INH_UT_LOC, INH_BS_LOC
    else:
        cls = UMaScenario if kind == "uma" else UMiScenario
        s = cls(CARRIER_FREQUENCY, "low", array(device), array(device), "downlink", **common)
        default_ut, default_bs = UT_LOC, BS_LOC
    custom = ut_loc is not None
    ut_loc, bs_loc = ut_loc or default_ut, bs_loc or default_bs
    num_ut, num_bs = len(ut_loc[0]), len(bs_loc[0])
    if kind == "inh":
        in_state = [[True] * num_ut]
    else:
        in_state = [[False] * num_ut] if custom else IN_STATE
    zeros = lambda n: torch.zeros(1, n, 3, **F64, device=device)  # noqa: E731
    t = lambda x: torch.tensor(x, **F64, device=device)  # noqa: E731
    s.set_topology(ut_loc=t(ut_loc), bs_loc=t(bs_loc),
                   ut_orientations=zeros(num_ut) if custom else t(UT_ORIENTATIONS),
                   bs_orientations=zeros(num_bs), ut_velocities=zeros(num_ut),
                   in_state=torch.tensor(in_state, device=device), los=True)
    return s


@pytest.mark.parametrize("prefix, kind, self_blocking",
                         [("a_uma", "uma", "portrait"), ("a_inh", "inh", "landscape")])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_model_a_losses_match_sionna(f, prefix, kind, self_blocking, device):
    s = scenario(kind, device)
    model = BlockageModelA(self_blocking)
    model.topology_updated(s)
    # The correlation filter is deterministic; the regions are Sionna's.
    assert rel(model.matrix_sqrt, f[f"{prefix}_matrix_sqrt"]) < 1e-12
    as_tensor = lambda name: torch.from_numpy(f[name]).to(device)  # noqa: E731
    model.blocker_phi, model.blocker_x, model.blocker_y = (
        as_tensor(f"{prefix}_blocker_{v}") for v in ("phi", "x", "y"))

    loss, los_loss = model(s, as_tensor(f"{prefix}_aoa"), as_tensor(f"{prefix}_zoa"),
                           s.los_aoa, s.los_zoa)
    assert rel(loss, f[f"{prefix}_cluster_loss"]) < 1e-12
    assert rel(los_loss, f[f"{prefix}_los_loss"]) < 1e-12


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_model_b_losses_match_sionna(f, device):
    s = scenario("umi", device)
    model = BlockageModelB(CENTERS, WIDTHS, HEIGHTS)
    model.topology_updated(s)
    loss, los_loss = model(s, torch.from_numpy(f["b_aoa"]).to(device),
                           torch.from_numpy(f["b_zoa"]).to(device), s.los_aoa, s.los_zoa)
    assert rel(loss, f["b_ray_loss"]) < 1e-12
    assert rel(los_loss, f["b_los_loss"]) < 1e-12


def test_model_a_region_draws():
    """Table 7.6.4.1-2: uniform centres, and x_k, y_k uniform in their ranges."""
    num_ut = 200
    ut_loc = [[[1000.0 * i, 0.0, 1.5] for i in range(num_ut)]]  # Far apart: independent.
    for kind, x_range, y_range in (("uma", (5.0, 15.0), (5.0, 5.0)),
                                   ("inh", (15.0, 45.0), (5.0, 15.0))):
        bs_loc = [[[0.0, 0.0, 3.0 if kind == "inh" else 25.0]]]
        s = scenario(kind, generator=torch.Generator().manual_seed(4), ut_loc=ut_loc,
                     bs_loc=bs_loc)
        model = BlockageModelA("none", num_non_self_blockers=50)
        model.topology_updated(s)
        phi, x, y = model.blocker_phi, model.blocker_x, model.blocker_y
        assert phi.shape == (1, num_ut, 50)
        assert abs(float(phi.mean()) - 180.0) < 3.0
        assert abs(float(phi.std()) - 360.0 / math.sqrt(12.0)) < 3.0
        assert x_range[0] <= float(x.min()) and float(x.max()) <= x_range[1]
        assert y_range[0] <= float(y.min()) and float(y.max()) <= y_range[1]


def test_model_a_centres_correlate_over_short_distances():
    """Two UTs 1 m apart see almost the same regions; 1 km apart, unrelated ones."""
    ut_loc = [[[0.0, 0.0, 1.5], [1.0, 0.0, 1.5], [1000.0, 0.0, 1.5]]]
    s = scenario("uma", generator=torch.Generator().manual_seed(5), ut_loc=ut_loc,
                 bs_loc=[[[0.0, 50.0, 25.0]]])
    model = BlockageModelA("none", num_non_self_blockers=4000)
    model.topology_updated(s)
    phi = model.blocker_phi[0]
    near = torch.corrcoef(phi[:2])[0, 1]
    far = torch.corrcoef(phi[[0, 2]])[0, 1]
    assert float(near) > 0.85  # exp(-1 / 10) ~ 0.90
    assert abs(float(far)) < 0.05


def test_models_check_their_arguments():
    with pytest.raises(ValueError, match="self_blocking"):
        BlockageModelA("upside-down")
    with pytest.raises(ValueError, match="num_non_self_blockers"):
        BlockageModelA("portrait", num_non_self_blockers=-1)
    with pytest.raises(ValueError, match="positive"):
        BlockageModelB(CENTERS, [0.5, 0.0, 1.0], HEIGHTS)
    with pytest.raises(ValueError, match="one entry per screen"):
        BlockageModelB(CENTERS, WIDTHS[:2], HEIGHTS)
    with pytest.raises(ValueError, match="centers"):
        BlockageModelB([1.0, 2.0, 3.0], WIDTHS, HEIGHTS)

    inf = InFScenario(CARRIER_FREQUENCY, "DH", array(), array(), "downlink", dtype=torch.float64)
    inf.set_topology(ut_loc=torch.tensor(INH_UT_LOC, **F64), bs_loc=torch.tensor(INH_BS_LOC, **F64),
                     ut_orientations=torch.zeros(1, 4, 3, **F64),
                     bs_orientations=torch.zeros(1, 2, 3, **F64),
                     ut_velocities=torch.zeros(1, 4, 3, **F64),
                     in_state=torch.ones(1, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="model B"):
        BlockageModelA("portrait").topology_updated(inf)
    with pytest.raises(RuntimeError, match="topology_updated"):
        model = BlockageModelA("portrait")
        model(inf, inf.los_aoa.unsqueeze(-1), inf.los_zoa.unsqueeze(-1), inf.los_aoa, inf.los_zoa)


@pytest.mark.parametrize("make", [lambda: BlockageModelA("portrait"),
                                  lambda: BlockageModelB(CENTERS, WIDTHS, HEIGHTS)])
def test_blockage_only_ever_attenuates(make):
    """A channel with blockage never carries more power than without it."""
    def mean_power(blockage):
        channel = UMa(CARRIER_FREQUENCY, "low", array(), array(), "downlink",
                      enable_shadow_fading=False, dtype=torch.float64,
                      generator=torch.Generator().manual_seed(8), blockage=blockage)
        t = lambda x: torch.tensor(x, **F64)  # noqa: E731
        channel.set_topology(ut_loc=t(UT_LOC), bs_loc=t(BS_LOC), ut_orientations=t(UT_ORIENTATIONS),
                             bs_orientations=torch.zeros(1, 2, 3, **F64),
                             ut_velocities=torch.zeros(1, 4, 3, **F64),
                             in_state=torch.tensor(IN_STATE), los=True)
        return torch.stack([(channel(None, 1, 1e3)[0].abs() ** 2).sum(dim=5)
                            for _ in range(50)]).mean()

    blocked, free = mean_power(make()), mean_power(None)
    assert float(blocked) < float(free)

"""Tests for the topology helpers in `phy/channel/topology`.

Deterministic parts are checked against Sionna 2.2.1; the random UT drops by
their geometry and statistics.
"""

import math

import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.channel import (
    drop_uts_in_sector,
    gen_single_sector_topology,
    gen_single_sector_topology_interferers,
    generate_uts_topology,
    random_ut_properties,
    relocate_uts,
    set_3gpp_scenario_parameters,
)

SCENARIOS = ("umi", "uma", "rma", "umi-calibration", "uma-calibration")
F64 = dict(dtype=torch.float64)


@pytest.fixture(scope="module")
def f():
    return load("phy/channel/utils.npz")


def seeded(seed, device="cpu"):
    return torch.Generator(device=device).manual_seed(seed)


def test_scenario_parameters_match_sionna(f):
    for s in SCENARIOS:
        assert rel(torch.stack(set_3gpp_scenario_parameters(s, **F64)), f[f"params_{s}"]) == 0
    custom = (20.0, 300.0, 12.0, 1.0, 22.5, 0.3, 1.0, 9.0)
    out = torch.stack(set_3gpp_scenario_parameters("uma", *custom, **F64))
    assert rel(out, f["params_custom"]) == 0
    with pytest.raises(ValueError, match="scenario"):
        set_3gpp_scenario_parameters("inh")


def test_relocate_uts_matches_sionna(f):
    out = relocate_uts(torch.from_numpy(f["reloc_ut"]), torch.from_numpy(f["reloc_sector"]),
                       torch.from_numpy(f["reloc_cell"]))
    assert rel(out, f["reloc_out"]) < 1e-14


def test_bs_location_and_orientation_match_sionna(f):
    for s in SCENARIOS:
        _, bs_loc, _, bs_ori, _, _ = gen_single_sector_topology(3, 4, s, **F64, generator=seeded(0))
        assert rel(bs_loc, f[f"bs_loc_{s}"]) == 0
        assert rel(bs_ori, f[f"bs_ori_{s}"]) < 1e-15


def _in_sector(xy, isd, d_min_xy):
    """True where `xy` lies in the sector at angles [0, 2 pi/3] of the hexagon of radius isd/2."""
    r = xy.norm(dim=-1)
    angle = torch.atan2(xy[..., 1], xy[..., 0])
    # Distance to the hexagon edge along the direction of each half's centre line (pi/6 or pi/2).
    centre = torch.where(angle < math.pi / 3, math.pi / 6, math.pi / 2)
    r_max = (isd / 2) / torch.cos(angle - centre)
    tol = 1e-9
    return ((angle >= -tol) & (angle <= 2 * math.pi / 3 + tol)
            & (r >= d_min_xy - tol) & (r <= r_max + tol))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_drop_uts_in_sector_is_uniform_over_the_sector(device):
    isd, d_min, bs_h, ut_h = 500.0, 35.0, 25.0, 1.5
    xy = drop_uts_in_sector(200, 500, d_min, isd, bs_h, ut_h, **F64, device=device,
                            generator=seeded(1, device)).cpu()
    assert xy.shape == (200, 500, 2)
    d_min_xy = math.sqrt(d_min**2 - (bs_h - ut_h) ** 2)
    assert bool(_in_sector(xy, isd, d_min_xy).all())

    # Uniform over the area: the two halves are equally likely, and the mean
    # squared distance matches the area-weighted mean over the sector.
    angle = torch.atan2(xy[..., 1], xy[..., 0])
    assert abs(float((angle < math.pi / 3).double().mean()) - 0.5) < 0.01
    r = isd / 2
    alpha = torch.linspace(-math.pi / 6, math.pi / 6, 20001, **F64)
    r_max2 = (r / torch.cos(alpha)) ** 2
    expected = float(((r_max2**2 - d_min_xy**4) / 2).mean() / ((r_max2 - d_min_xy**2)).mean())
    assert abs(float(xy.square().sum(-1).mean()) / expected - 1) < 0.01


def test_drop_uts_minimum_distance_is_at_least_the_height_difference():
    xy = drop_uts_in_sector(10, 1000, 5.0, 200.0, bs_height=30.0, ut_height=0.0, **F64,
                            generator=seeded(2))
    assert float(xy.norm(dim=-1).min()) >= -1e-9


def test_random_ut_properties_statistics():
    ori, vel, indoor = random_ut_properties(400, 500, 0.8, 1.0, 3.0, **F64, generator=seeded(3))
    assert ori.shape == vel.shape == (400, 500, 3) and indoor.shape == (400, 500)
    assert indoor.dtype == torch.bool
    assert abs(float(indoor.double().mean()) - 0.8) < 0.005
    assert bool((ori >= -math.pi / 2).all() & (ori < math.pi / 2).all())
    assert torch.allclose(ori.mean(dim=(0, 1)), torch.zeros(3, **F64), atol=0.01)
    speed = vel[..., :2].norm(dim=-1)
    assert bool((speed >= 1.0 - 1e-12).all() & (speed <= 3.0).all())
    assert abs(float(speed.mean()) - 2.0) < 0.01
    assert bool((vel[..., 2] == 0).all())
    # Directions are uniform, so the mean velocity is zero.
    assert torch.allclose(vel[..., :2].mean(dim=(0, 1)), torch.zeros(2, **F64), atol=0.01)


def test_generate_uts_topology_cell_uses_all_three_sectors():
    centre = torch.tensor([100.0, -40.0], **F64)
    loc, _, _, _ = generate_uts_topology(50, 300, "cell", centre, 10.0, 200.0, 1.5, 22.5, 0.5,
                                         0.0, 0.0, **F64, generator=seeded(4))
    assert loc.shape == (50, 300, 3)
    rel_xy = loc[..., :2] - centre
    angle = torch.atan2(rel_xy[..., 1], rel_xy[..., 0]) % (2 * math.pi)
    sector = (angle // (2 * math.pi / 3)).long()
    counts = torch.bincount(sector.flatten(), minlength=3).double() / sector.numel()
    assert torch.allclose(counts, torch.full((3,), 1 / 3, **F64), atol=0.01)
    # Heights uniform in [1.5, 22.5].
    z = loc[..., 2]
    assert bool((z >= 1.5).all() & (z <= 22.5).all())
    assert abs(float(z.mean()) - 12.0) < 0.1
    with pytest.raises(ValueError, match="drop_area"):
        generate_uts_topology(1, 1, "site", centre, 10.0, 200.0, 1.5, 1.5, 0.5, 0.0, 0.0)


def test_single_sector_topology_shapes_and_geometry():
    ut_loc, bs_loc, ut_ori, bs_ori, ut_vel, indoor = gen_single_sector_topology(
        8, 30, "umi", **F64, generator=seeded(5))
    assert ut_loc.shape == ut_ori.shape == ut_vel.shape == (8, 30, 3)
    assert bs_loc.shape == bs_ori.shape == (8, 1, 3) and indoor.shape == (8, 30)
    assert bool(_in_sector(ut_loc[..., :2], 200.0, math.sqrt(10.0**2 - 8.5**2)).all())
    assert bool((ut_loc[..., 2] == 1.5).all())


def test_interferers_are_in_the_neighbouring_cells():
    isd = 500.0
    ut_loc, bs_loc, *_, indoor = gen_single_sector_topology_interferers(
        20, 10, 40, "uma", **F64, generator=seeded(6))
    assert ut_loc.shape == (20, 50, 3) and indoor.shape == (20, 50)
    served, inter = ut_loc[:, :10, :2], ut_loc[:, 10:, :2]
    assert bool(_in_sector(served, isd, math.sqrt(35.0**2 - 23.5**2)).all())
    # Each interferer lies within a hexagon (radius isd/sqrt(3)) of one of the two cells.
    centres = torch.tensor([[0.0, isd], [isd * math.cos(math.pi / 6), isd * math.sin(math.pi / 6)]],
                           **F64)
    dist = (inter.unsqueeze(-2) - centres).norm(dim=-1).min(dim=-1).values
    assert float(dist.max()) <= isd / math.sqrt(3) + 1e-9
    nearest = (inter.unsqueeze(-2) - centres).norm(dim=-1).argmin(dim=-1)
    assert abs(float(nearest.double().mean()) - 0.5) < 0.05

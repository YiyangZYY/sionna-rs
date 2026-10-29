"""Tests for the UMa LSP and ray generators.

Both draw random numbers, and this project's RNG is not Sionna's, so they are
compared by their statistics against the moments in
`fixtures/phy/channel/tr38901/uma_statistics.npz`, and by the invariants
TR 38.901 Section 7.5 states for them.
"""

import math

import numpy as np
import pytest
import torch
from conftest import gpu, load

from sionna_rs.phy.channel.tr38901 import LSPGenerator, PanelArray, RaysGenerator, UMaScenario

F64 = dict(dtype=torch.float64)
CARRIER_FREQUENCY = 28e9
BATCH_SIZE = 256
NUM_DRAWS = 40
ANGLES = ("aoa", "aod", "zoa", "zod")
LSP_NAMES = ("ds", "asd", "asa", "sf", "k_factor", "zsa", "zsd")

# Repeated exactly as tools/fixtures/phy/channel/tr38901/uma_statistics.py sets them.
BS_LOC = [[0.0, 0.0, 25.0]]
UT_LOC = [[-100.0, 40.0, 1.5], [-260.0, 180.0, 1.5],
          [-60.0, -150.0, 1.5], [-310.0, 90.0, 1.5]]
IN_STATE = [False, False, True, True]
LOS = [[True, False, True, False]]
DISTANCE_2D_IN = [0.0, 0.0, 14.0, 6.0]


@pytest.fixture(scope="module")
def f():
    return load("phy/channel/tr38901/uma_statistics.npz")


def build(batch_size=BATCH_SIZE, device="cpu", seed=9001, ut_loc=UT_LOC, los=None, **kwargs):
    """The fixture's scenario, its LSP generator and its ray generator.

    A `ut_loc` of its own keeps the first UTs' states and places the rest
    outdoors in NLoS.
    """
    array = PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                       polarization_type="V", antenna_pattern="omni",
                       carrier_frequency=CARRIER_FREQUENCY, dtype=torch.complex128,
                       device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    scenario = UMaScenario(CARRIER_FREQUENCY, "low", array, array, "uplink",
                           dtype=torch.float64, device=device, generator=generator,
                           **kwargs)
    num_ut, num_bs = len(ut_loc), len(BS_LOC)
    pad = [False] * max(0, num_ut - len(IN_STATE))
    scenario.set_topology(
        ut_loc=torch.tensor([ut_loc] * batch_size, **F64, device=device),
        bs_loc=torch.tensor([BS_LOC] * batch_size, **F64, device=device),
        ut_orientations=torch.zeros(batch_size, num_ut, 3, **F64, device=device),
        bs_orientations=torch.zeros(batch_size, num_bs, 3, **F64, device=device),
        ut_velocities=torch.zeros(batch_size, num_ut, 3, **F64, device=device),
        in_state=torch.tensor([(IN_STATE + pad)[:num_ut]] * batch_size, device=device),
        los=los if los is not None else torch.tensor([[(LOS[0] + pad)[:num_ut]]] * batch_size,
                                                     device=device),
        distance_2d_in=torch.tensor([(DISTANCE_2D_IN + [0.0] * len(pad))[:num_ut]]
                                    * batch_size, **F64, device=device),
    )
    lsp_generator = LSPGenerator(scenario)
    lsp_generator.topology_updated()
    rays_generator = RaysGenerator(scenario)
    rays_generator.topology_updated()
    return scenario, lsp_generator, rays_generator


def moments(lsp_generator, rays_generator, num_draws=NUM_DRAWS) -> dict:
    """The same moments the fixture script accumulates from Sionna."""
    totals: dict[str, torch.Tensor] = {}

    def add(name, value):
        totals[name] = value.clone() if name not in totals else totals[name] + value

    for _ in range(num_draws):
        lsp = lsp_generator()
        log_lsp = torch.log10(torch.stack([getattr(lsp, n) for n in LSP_NAMES], dim=-1))
        add("lsp", log_lsp.sum(dim=0))
        add("lsp_outer", (log_lsp.unsqueeze(-1) * log_lsp.unsqueeze(-2)).sum(dim=0))

        rays = rays_generator(lsp)
        add("delays", rays.delays.sum(dim=0))
        add("powers", rays.powers.sum(dim=0))
        weight = rays.powers.unsqueeze(-1) / rays.aoa.shape[-1]
        add("weight", weight.expand_as(rays.aoa).sum(dim=(0, 3, 4)))
        for name in ANGLES:
            angle = getattr(rays, name)
            add(name + "_sin", (weight * torch.sin(angle)).sum(dim=(0, 3, 4)))
            add(name + "_cos", (weight * torch.cos(angle)).sum(dim=(0, 3, 4)))
        log_xpr = torch.log10(rays.xpr)
        add("log_xpr", (weight * log_xpr).sum(dim=(0, 3, 4)))
        add("log_xpr_sq", (weight * log_xpr**2).sum(dim=(0, 3, 4)))

    count = BATCH_SIZE * num_draws
    mean = totals["lsp"] / count
    covariance = totals["lsp_outer"] / count - mean.unsqueeze(-1) * mean.unsqueeze(-2)
    std = torch.sqrt(torch.diagonal(covariance, dim1=-2, dim2=-1))
    out = {"log_lsp_mean": mean, "log_lsp_std": std,
           "log_lsp_corr": covariance / (std.unsqueeze(-1) * std.unsqueeze(-2)),
           "delays_mean": totals["delays"] / count, "powers_mean": totals["powers"] / count}
    weight = totals["weight"]
    for name in ANGLES:
        out[f"{name}_sin"] = totals[name + "_sin"] / weight
        out[f"{name}_cos"] = totals[name + "_cos"] / weight
    xpr_mean = totals["log_xpr"] / weight
    out["log_xpr_mean"] = xpr_mean
    out["log_xpr_std"] = torch.sqrt(totals["log_xpr_sq"] / weight - xpr_mean**2)
    return {name: value.detach().cpu().numpy() for name, value in out.items()}


@pytest.fixture(scope="module")
def ours():
    _, lsp_generator, rays_generator = build()
    return moments(lsp_generator, rays_generator)


def test_the_lsp_distribution_matches_sionna(f, ours):
    """The seven LSPs are log-normal with the means and stds of Table 7.5-6."""
    assert np.abs(ours["log_lsp_mean"] - f["log_lsp_mean"]).max() < 0.04
    # An NLoS link has no K-factor, so its std is exactly zero and no ratio.
    varies = f["log_lsp_std"] > 0.0
    ratio = ours["log_lsp_std"][varies] / f["log_lsp_std"][varies]
    assert np.abs(ratio - 1.0).max() < 0.04
    assert float(ours["log_lsp_std"][~varies].max()) == 0.0


def test_the_lsps_are_cross_correlated_as_the_tables_ask(f, ours):
    varies = f["log_lsp_std"] > 0.0
    pair = varies[..., None] & varies[..., None, :]
    difference = np.abs(ours["log_lsp_corr"] - f["log_lsp_corr"])[pair]
    assert difference.max() < 0.06


def test_the_cluster_delays_and_powers_match_sionna(f, ours):
    """Compared over the clusters the links actually have."""
    used = f["powers_mean"] > 1e-4
    assert np.abs(ours["powers_mean"][used] / f["powers_mean"][used] - 1.0).max() < 0.12
    # The first delay is the reference and exactly zero, so it has no ratio.
    delayed = used & (f["delays_mean"] > 0.0)
    assert np.abs(ours["delays_mean"][delayed] / f["delays_mean"][delayed] - 1.0).max() < 0.08
    # The powers of each link sum to one, bar the clusters pruned at 25 dB.
    total = f["powers_mean"].sum(axis=-1)
    assert np.abs(ours["powers_mean"].sum(axis=-1) - total).max() < 0.01


def test_the_ray_angles_match_sionna(f, ours):
    for name in ANGLES:
        for part in ("sin", "cos"):
            key = f"{name}_{part}"
            assert np.abs(ours[key] - f[key]).max() < 0.02, key


def test_the_cross_polarization_ratios_match_sionna(f, ours):
    assert np.abs(ours["log_xpr_mean"] - f["log_xpr_mean"]).max() < 0.01
    assert np.abs(ours["log_xpr_std"] / f["log_xpr_std"] - 1.0).max() < 0.02


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_the_rays_obey_the_model(device):
    scenario, lsp_generator, rays_generator = build(batch_size=32, device=device)
    lsp = lsp_generator()
    rays = rays_generator(lsp)

    assert bool((rays.delays.diff(dim=-1) >= 0.0).all())  # Step 5 sorts the delays.
    assert float(rays.delays[..., 0].abs().max()) == 0.0  # The first is the reference.
    assert bool((rays.powers >= 0.0).all())
    # A link has as many clusters as its state allows: 12 on LoS or O2I, 20 NLoS.
    counts = (rays.powers > 0.0).sum(dim=-1)
    assert int(counts.max()) <= scenario.num_clusters_nlos
    nlos_outdoor = ~scenario.los & ~scenario.indoor.unsqueeze(1)
    assert int(counts[scenario.los].max()) <= scenario.num_clusters_los
    assert int(counts[nlos_outdoor].max()) <= scenario.num_clusters_nlos

    # Angles stay in their ranges, and the spreads respect their caps.
    assert float(rays.aoa.abs().max()) <= math.pi + 1e-12
    assert float(rays.zoa.min()) >= 0.0 and float(rays.zoa.max()) <= math.pi + 1e-12
    assert float(rays.zod.min()) >= 0.0 and float(rays.zod.max()) <= math.pi + 1e-12
    assert float(lsp.asa.max()) <= 104.0 and float(lsp.asd.max()) <= 104.0
    assert float(lsp.zsa.max()) <= 52.0 and float(lsp.zsd.max()) <= 52.0
    assert rays.phases is None  # Step 10 draws them unless spatial consistency is on.


def test_a_los_links_first_cluster_sits_on_the_los_direction():
    scenario, lsp_generator, rays_generator = build(batch_size=16)
    rays = rays_generator(lsp_generator())
    # Step 7 removes the first cluster's random offset on a LoS link, so its
    # rays straddle the LoS angle by the ray offsets alone.
    los_aoa = torch.deg2rad(scenario.los_aoa)
    first = rays.aoa[..., 0, :].mean(dim=-1)
    error = torch.remainder(first - los_aoa + math.pi, 2 * math.pi) - math.pi
    assert float(error[scenario.los].abs().max()) < 1e-9
    assert float(error[~scenario.los].abs().max()) > 1e-3


def test_the_rays_of_a_cluster_are_only_permuted():
    """Step 8 couples the rays at random, which reorders but never changes them."""
    _, lsp_generator, rays_generator = build(batch_size=8)
    lsp = lsp_generator()
    rays = rays_generator(lsp)
    for angles in (rays.aoa, rays.aod, rays.zoa, rays.zod):
        counts = angles.shape[-1]
        assert counts == 20
        spread = angles.sort(dim=-1).values.diff(dim=-1)
        assert bool((spread >= -1e-15).all())


def test_the_lsps_correlate_over_space():
    """Nearby UTs share their LSPs; distant ones do not (WINNER II 3.3.1)."""
    # Three outdoor NLoS UTs: two a metre apart, one far away.
    ut_loc = [[-200.0, 0.0, 1.5], [-200.0, 1.0, 1.5], [-200.0, 400.0, 1.5]]
    array = PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                       polarization_type="V", antenna_pattern="omni",
                       carrier_frequency=CARRIER_FREQUENCY, dtype=torch.complex128)
    generator = torch.Generator().manual_seed(5)
    scenario = UMaScenario(CARRIER_FREQUENCY, "low", array, array, "uplink",
                           dtype=torch.float64, generator=generator)
    batch_size = 4096
    zeros = torch.zeros(batch_size, 3, 3, **F64)
    scenario.set_topology(
        ut_loc=torch.tensor([ut_loc] * batch_size, **F64),
        bs_loc=torch.tensor([BS_LOC] * batch_size, **F64),
        ut_orientations=zeros, bs_orientations=torch.zeros(batch_size, 1, 3, **F64),
        ut_velocities=zeros, in_state=torch.zeros(batch_size, 3, dtype=torch.bool),
        los=False,
    )
    lsp_generator = LSPGenerator(scenario)
    lsp_generator.topology_updated()
    log_sf = torch.log10(lsp_generator().sf)[:, 0, :]
    corr = torch.corrcoef(log_sf.T)
    # The shadow fading correlates over 50 m, so a 1 m gap keeps it nearly tied.
    assert float(corr[0, 1]) > 0.95
    assert abs(float(corr[0, 2])) < 0.1


def test_path_loss_can_be_switched_off():
    _, lsp_generator, _ = build(batch_size=8, enable_pathloss=False)
    assert lsp_generator().pathloss is None
    _, with_pathloss, _ = build(batch_size=8)
    assert with_pathloss().pathloss.shape == (8, 1, 4)


def test_spatial_consistency_ties_co_located_uts():
    """Two UTs at one point see the same field, so they draw the same values.

    The rule only holds within a link state: Section 7.6.3.4 leaves LoS, NLoS
    and O2I links uncorrelated, which the LoS UT here shows.
    """
    ut_loc = [[-200.0, 0.0, 1.5], [-200.0, 0.0, 1.5], [-200.0, 300.0, 1.5]]
    scenario, lsp_generator, rays_generator = build(
        batch_size=4, ut_loc=ut_loc, los=False, spatial_consistency=True
    )
    lsp = lsp_generator()
    rays = rays_generator(lsp)
    for value in (lsp.ds, lsp.asa, lsp.sf):
        tied = value[:, :, 0] / value[:, :, 1]
        assert float((tied - 1.0).abs().max()) < 1e-9
    assert float((rays.delays[:, :, 0] - rays.delays[:, :, 1]).abs().max()) < 1e-18
    assert float((rays.aoa[:, :, 0] - rays.aoa[:, :, 1]).abs().max()) < 1e-12
    assert float((rays.delays[:, :, 0] - rays.delays[:, :, 2]).abs().max()) > 1e-12
    # With spatial consistency the generator also draws the Step 10 phases.
    assert rays.phases is not None and rays.phases.shape[-1] == 4


def test_co_sited_sectors_share_their_lsps():
    """Sectors at one site are one site, so their links draw together."""
    array = PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                       polarization_type="V", antenna_pattern="omni",
                       carrier_frequency=CARRIER_FREQUENCY, dtype=torch.complex128)
    generator = torch.Generator().manual_seed(3)
    scenario = UMaScenario(CARRIER_FREQUENCY, "low", array, array, "uplink",
                           dtype=torch.float64, generator=generator)
    bs_loc = [[0.0, 0.0, 25.0]] * 3 + [[500.0, 0.0, 25.0]]
    scenario.set_topology(
        ut_loc=torch.tensor([UT_LOC] * 8, **F64),
        bs_loc=torch.tensor([bs_loc] * 8, **F64),
        ut_orientations=torch.zeros(8, 4, 3, **F64),
        bs_orientations=torch.zeros(8, 4, 3, **F64),
        ut_velocities=torch.zeros(8, 4, 3, **F64),
        in_state=torch.tensor([IN_STATE] * 8), los=False,
    )
    assert scenario.bs_site_representatives[0].tolist() == [0, 0, 0, 3]
    lsp_generator = LSPGenerator(scenario)
    lsp_generator.topology_updated()
    lsp = lsp_generator()
    assert float((lsp.ds[:, 0] - lsp.ds[:, 2]).abs().max()) == 0.0
    assert float((lsp.ds[:, 0] - lsp.ds[:, 3]).abs().max()) > 0.0

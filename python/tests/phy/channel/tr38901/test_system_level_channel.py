"""Tests for `SystemLevelChannel` and the UMa, UMi and RMa models.

Given the same LSPs, rays and Step 10 phases, the channel is deterministic, so
the fixture's Sionna realisations are fed to sionna-rs and must give the same
coefficients and delays: this checks how Steps 10 to 12 are composed in both
link directions. The full random pipeline is then checked by its invariants.
"""

import math

import numpy as np
import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.channel import GenerateOFDMChannel
from sionna_rs.phy.channel.tr38901 import LSP, RMa, PanelArray, Rays, UMa, UMi
from sionna_rs.phy.ofdm import ResourceGrid

F64 = dict(dtype=torch.float64)
CARRIER_FREQUENCY = 3.5e9
LSP_NAMES = ("ds", "asd", "asa", "sf", "k_factor", "zsa", "zsd", "pathloss")
RAY_NAMES = ("delays", "powers", "aoa", "aod", "zoa", "zod", "xpr", "phases")

# Repeated exactly as tools/fixtures/phy/channel/tr38901/system_level_channel.py sets them.
NUM_TIME_STEPS = 2
SAMPLING_FREQUENCY = 2e3
BS_LOC = [[[0.0, 0.0, 25.0], [350.0, 120.0, 30.0]]]
UT_LOC = [[[80.0, 30.0, 1.5], [-150.0, 220.0, 1.5], [200.0, -60.0, 7.5]]]
BS_ORIENTATIONS = [[[0.3, 0.1, 0.0], [2.2, -0.05, 0.1]]]
UT_ORIENTATIONS = [[[1.0, 0.2, -0.3], [-2.0, 0.0, 0.4], [0.5, -0.1, 0.0]]]
UT_VELOCITIES = [[[10.0, -3.0, 0.0], [0.0, 25.0, 0.5], [-1.0, 1.0, 0.0]]]
IN_STATE = [[False, False, True]]
LOS = [[[True, False, False], [False, True, False]]]
DISTANCE_2D_IN = [[0.0, 0.0, 6.0]]
IN_CAR = [[True, False, False]]


@pytest.fixture(scope="module")
def f():
    return load("phy/channel/tr38901/system_level_channel.npz")


def antenna_arrays(device="cpu", carrier_frequency=CARRIER_FREQUENCY):
    ut_array = PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                          polarization_type="V", antenna_pattern="omni",
                          carrier_frequency=carrier_frequency, dtype=torch.complex128,
                          device=device)
    bs_array = PanelArray(num_rows_per_panel=2, num_cols_per_panel=1, polarization="dual",
                          polarization_type="VH", antenna_pattern="38.901",
                          carrier_frequency=carrier_frequency, dtype=torch.complex128,
                          device=device)
    return ut_array, bs_array


def fixture_channel(model, direction, device="cpu"):
    ut_array, bs_array = antenna_arrays(device)
    kwargs = dict(dtype=torch.float64, device=device)
    if model == "uma":
        channel = UMa(CARRIER_FREQUENCY, "low", ut_array, bs_array, direction, **kwargs)
        extra = {}
    else:
        channel = RMa(CARRIER_FREQUENCY, ut_array, bs_array, direction, **kwargs)
        extra = {"in_car": torch.tensor(IN_CAR, device=device)}
    t = lambda x: torch.tensor(x, **F64, device=device)  # noqa: E731
    channel.set_topology(
        ut_loc=t(UT_LOC), bs_loc=t(BS_LOC), ut_orientations=t(UT_ORIENTATIONS),
        bs_orientations=t(BS_ORIENTATIONS), ut_velocities=t(UT_VELOCITIES),
        in_state=torch.tensor(IN_STATE, device=device), los=torch.tensor(LOS, device=device),
        distance_2d_in=t(DISTANCE_2D_IN), **extra,
    )
    return channel


@pytest.mark.parametrize("model, direction, blockage",
                         [("uma", "downlink", None), ("uma", "uplink", None),
                          ("rma", "downlink", None), ("uma", "downlink", "a"),
                          ("uma", "uplink", "b")])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_composition_matches_sionna(f, model, direction, blockage, device):
    prefix = f"{model}_{direction}" + (f"_blockage_{blockage}" if blockage else "")
    as_tensor = lambda name: torch.from_numpy(f[name]).to(device, torch.float64)  # noqa: E731
    lsp = LSP(**{name: as_tensor(f"{prefix}_lsp_{name}") for name in LSP_NAMES})
    rays = Rays(**{name: as_tensor(f"{prefix}_rays_{name}") for name in RAY_NAMES})
    if blockage:
        # Recorded in the downlink view, before the channel turns them round.
        rays.strongest_clusters = torch.from_numpy(
            f[f"{prefix}_rays_strongest_cluster_indices"]).to(device)
        rays.los_blockage_loss_db = as_tensor(f"{prefix}_rays_los_blockage_loss_db")
        rays.blockage_in_powers = bool(f[f"{prefix}_rays_blockage_in_powers"])
        loss = as_tensor(f"{prefix}_rays_blockage_loss_db")
        # Model A's loss is per cluster, already in the powers.
        rays.blockage_loss_db = (loss.unsqueeze(-1).expand_as(rays.aoa)
                                 if rays.blockage_in_powers else loss)

    channel = fixture_channel(model, direction, device)
    a, tau, _ = channel._channel(lsp, rays, NUM_TIME_STEPS, SAMPLING_FREQUENCY)
    # A few ulps of float64: each ray's sum runs in a different order.
    assert rel(a, f[f"{prefix}_a"]) < 1e-11
    assert rel(tau, f[f"{prefix}_tau"]) < 1e-12


# ---------------------------------------------------------------------------
# The full random pipeline


def random_drop(channel, batch_size=4, num_ut=6, num_bs=3, seed=0, h_bs=25.0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    ut_loc = (torch.rand(batch_size, num_ut, 3, generator=g, **F64) * 400.0 - 200.0) * scale
    ut_loc[..., 2] = 1.5
    bs_loc = torch.tensor([[0.0, 0.0, h_bs], [300.0 * scale, 0.0, h_bs],
                           [0.0, 300.0 * scale, h_bs]], **F64)[:num_bs]
    channel.set_topology(
        ut_loc=ut_loc, bs_loc=bs_loc.expand(batch_size, -1, -1),
        ut_orientations=torch.zeros(batch_size, num_ut, 3, **F64),
        bs_orientations=torch.zeros(batch_size, num_bs, 3, **F64),
        ut_velocities=torch.rand(batch_size, num_ut, 3, generator=g, **F64),
        in_state=torch.rand(batch_size, num_ut, generator=g) < 0.3,
    )


@pytest.mark.parametrize("model", ["uma", "umi", "rma"])
@pytest.mark.parametrize("direction", ["downlink", "uplink"])
def test_shapes_and_step_12(model, direction):
    """Without path loss or shadow fading each link carries unit mean power.

    Step 11 normalises the cluster powers of every link to one, so with
    single-antenna, isotropic ends the average power of a link over many
    channel draws is one.
    """
    array = PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                       polarization_type="V", antenna_pattern="omni",
                       carrier_frequency=CARRIER_FREQUENCY, dtype=torch.complex128)
    g = torch.Generator().manual_seed(1)
    common = dict(enable_pathloss=False, enable_shadow_fading=False, dtype=torch.float64,
                  generator=g, always_generate_lsp=True)
    if model == "uma":
        channel = UMa(CARRIER_FREQUENCY, "low", array, array, direction, **common)
    elif model == "umi":
        channel = UMi(CARRIER_FREQUENCY, "low", array, array, direction, **common)
    else:
        channel = RMa(CARRIER_FREQUENCY, array, array, direction, **common)
    random_drop(channel, h_bs={"uma": 25.0, "umi": 10.0, "rma": 35.0}[model],
                scale={"uma": 1.0, "umi": 0.5, "rma": 4.0}[model])

    a, tau = channel(4, 3, 1e3)
    num_rx, num_tx = (6, 3) if direction == "downlink" else (3, 6)
    assert a.shape[:5] == (4, num_rx, 1, num_tx, 1) and a.shape[6] == 3
    assert tau.shape == (4, num_rx, num_tx, a.shape[5])
    assert a.dtype == torch.complex128 and not a.requires_grad
    # Delays are sorted and start at zero; padded paths have zero power.
    assert float(tau.min()) >= 0.0
    assert float((tau[..., 1:] - tau[..., :-1]).min()) >= 0.0

    power = torch.stack([(channel(None, 1, 1e3)[0].abs() ** 2).sum(dim=5)
                         for _ in range(100)]).mean()
    assert abs(float(power) - 1.0) < 0.05


def test_pathloss_and_shadow_fading_scale_the_link():
    """Step 12 multiplies each link by 10^(-PL/20) * sqrt(SF)."""
    ut_array, bs_array = antenna_arrays()
    channel = UMa(CARRIER_FREQUENCY, "low", ut_array, bs_array, "uplink",
                  dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    random_drop(channel)
    lsp = channel._lsp
    rays = channel._rays_generator(lsp)
    # Fix the Step 10 phases, so both calls see the same rays.
    rays.phases = torch.rand((*rays.aoa.shape, 4), **F64) * (2.0 * math.pi) - math.pi
    a, _, _ = channel._channel(lsp, rays, 1, 1e3)

    plain = channel.scenario.pathloss_enabled, channel.scenario.shadow_fading_enabled
    channel.scenario.pathloss_enabled = channel.scenario.shadow_fading_enabled = False
    a_unit, _, _ = channel._channel(lsp, rays, 1, 1e3)
    channel.scenario.pathloss_enabled, channel.scenario.shadow_fading_enabled = plain

    # Uplink: a is [batch, num_bs, num_bs_ant, num_ut, num_ut_ant, paths, time].
    gain = 10.0 ** (-lsp.pathloss / 20.0) * lsp.sf.sqrt()  # [batch, num_bs, num_ut]
    expected = a_unit * gain.reshape(*gain.shape[:2], 1, gain.shape[2], 1, 1, 1)
    assert rel(a, expected.numpy()) < 1e-12


def test_lsps_are_kept_per_topology():
    array = antenna_arrays()[0]
    channel = UMa(CARRIER_FREQUENCY, "low", array, array, "downlink", dtype=torch.float64,
                  generator=torch.Generator().manual_seed(2))
    random_drop(channel)
    first = channel._lsp
    channel(None, 1, 1e3)
    assert channel._lsp is first
    # A topology update draws new LSPs; a no-op one does not.
    channel.set_topology()
    assert channel._lsp is first
    channel.set_topology(los=True)
    assert channel._lsp is not first
    assert channel.sample_lsp().ds.shape == first.ds.shape

    channel.return_rays = True
    a, tau, rays = channel(None, 1, 1e3)
    assert rays.powers.shape[:3] == (4, 3, 6)


def test_the_channel_checks_its_use():
    array = antenna_arrays()[0]
    channel = UMi(CARRIER_FREQUENCY, "low", array, array, "downlink", dtype=torch.float64)
    with pytest.raises(RuntimeError, match="set_topology"):
        channel(None, 1, 1e3)
    with pytest.raises(RuntimeError, match="set_topology"):
        channel.sample_lsp()
    random_drop(channel, h_bs=10.0, scale=0.5)
    with pytest.raises(ValueError, match="batch_size"):
        channel(8, 1, 1e3)


def test_drives_generate_ofdm_channel():
    """The model takes the `(batch_size, num_time_steps, sampling_frequency)` call."""
    ut_array, bs_array = antenna_arrays()
    channel = UMa(CARRIER_FREQUENCY, "low", ut_array, bs_array, "downlink",
                  dtype=torch.float64, generator=torch.Generator().manual_seed(4))
    random_drop(channel)
    rg = ResourceGrid(num_ofdm_symbols=14, fft_size=64, subcarrier_spacing=30e3,
                      num_tx=3, num_streams_per_tx=1)
    h = GenerateOFDMChannel(channel, rg)(4)
    assert h.shape == (4, 6, 1, 3, 4, 14, 64)
    assert bool(torch.isfinite(h).all())
    assert np.isfinite(math.log10(float((h.abs() ** 2).mean())))

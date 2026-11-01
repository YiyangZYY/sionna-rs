"""Test vectors for `SystemLevelChannel`: how it composes Steps 1 to 12.

Writes `fixtures/phy/channel/tr38901/system_level_channel.npz` in double
precision on CPU. The LSPs and rays are random, so this records one Sionna
realisation of each, with the initial phases of Step 10 fixed too, and the
channel Sionna builds from them. Given the same LSPs, rays and phases, the
channel is deterministic: the test feeds them to sionna-rs and expects the same
coefficients and delays. It covers the uplink transposition, the moving end,
the orientations of each end, Step 12, and blockage: model A (losses folded
into the cluster powers) on a downlink, model B (per-ray losses) on an uplink.

The random inputs are rounded to float32 (the phases to float16) before Sionna
uses them, so they can be stored that way without changing what either side
computes.

    python tools/fixtures/phy/channel/tr38901/system_level_channel.py
"""

import math
from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.channel.tr38901 import RMa, UMa, PanelArray

OUT = Path(__file__).parents[5] / "fixtures" / "phy" / "channel" / "tr38901"
VERSION = {"sionna_version": np.str_(sionna.__version__)}
D = dict(precision="double", device="cpu")
F64 = dict(dtype=torch.float64)

CARRIER_FREQUENCY = 3.5e9
NUM_TIME_STEPS = 2
SAMPLING_FREQUENCY = 2e3
LSP_NAMES = ("ds", "asd", "asa", "sf", "k_factor", "zsa", "zsd", "pathloss")
RAY_NAMES = ("delays", "powers", "aoa", "aod", "zoa", "zod", "xpr", "phases")

# One batch example, two base stations at different sites, three UTs: one LoS,
# one NLoS, one indoor. Orientations and velocities are all non-zero, so a
# mix-up of the two ends shows.
BS_LOC = [[[0.0, 0.0, 25.0], [350.0, 120.0, 30.0]]]
UT_LOC = [[[80.0, 30.0, 1.5], [-150.0, 220.0, 1.5], [200.0, -60.0, 7.5]]]
BS_ORIENTATIONS = [[[0.3, 0.1, 0.0], [2.2, -0.05, 0.1]]]
UT_ORIENTATIONS = [[[1.0, 0.2, -0.3], [-2.0, 0.0, 0.4], [0.5, -0.1, 0.0]]]
UT_VELOCITIES = [[[10.0, -3.0, 0.0], [0.0, 25.0, 0.5], [-1.0, 1.0, 0.0]]]
IN_STATE = [[False, False, True]]
LOS = [[[True, False, False], [False, True, False]]]
DISTANCE_2D_IN = [[0.0, 0.0, 6.0]]
IN_CAR = [[True, False, False]]
# Model B screens: a person between UT 0 and BS 0, and a truck beside UT 1.
SCREEN_CENTERS = [[75.0, 28.1, 1.5], [-146.0, 216.0, 2.0]]
SCREEN_WIDTHS = [1.0, 8.0]
SCREEN_HEIGHTS = [2.0, 3.5]
# The optional ray fields blockage adds.
BLOCKAGE_NAMES = ("strongest_cluster_indices", "blockage_loss_db", "los_blockage_loss_db")


def round_to_float32(x):
    return x.to(torch.float32).to(x.dtype)


class RecordingRays(torch.nn.Module):
    """Wraps Sionna's ray sampler: fixes the Step 10 phases and keeps a copy."""

    def __init__(self, inner, generator):
        super().__init__()
        self.inner = inner
        self.generator = generator
        self.recorded = None

    def forward(self, lsp):
        rays = self.inner(lsp)
        rays.phases = (torch.rand((*rays.aoa.shape, 4), generator=self.generator, **F64)
                       * (2.0 * math.pi) - math.pi).to(torch.float16).to(torch.float64)
        for name in RAY_NAMES:
            setattr(rays, name, round_to_float32(getattr(rays, name)))
        for name in BLOCKAGE_NAMES[1:]:
            if getattr(rays, name) is not None:
                setattr(rays, name, round_to_float32(getattr(rays, name)))
        # The channel transposes the rays in place for the uplink, so copy now.
        self.recorded = {name: getattr(rays, name).clone() for name in RAY_NAMES}
        if rays.blockage_loss_db is not None:
            self.recorded.update({name: getattr(rays, name).clone() for name in BLOCKAGE_NAMES})
            self.recorded["blockage_in_powers"] = torch.tensor(
                rays.blockage_loss_applied_to_powers)
            if rays.blockage_loss_applied_to_powers:
                # Model A: one loss per cluster, repeated over its rays.
                self.recorded["blockage_loss_db"] = self.recorded["blockage_loss_db"][..., 0]
        return rays


def antenna_arrays():
    ut_array = PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                          polarization_type="V", antenna_pattern="omni",
                          carrier_frequency=CARRIER_FREQUENCY, **D)
    bs_array = PanelArray(num_rows_per_panel=2, num_cols_per_panel=1, polarization="dual",
                          polarization_type="VH", antenna_pattern="38.901",
                          carrier_frequency=CARRIER_FREQUENCY, **D)
    return ut_array, bs_array


def run(model, direction, seed, blockage=None):
    torch.manual_seed(seed)
    ut_array, bs_array = antenna_arrays()
    if blockage == "A":
        blockage_args = dict(enable_blockage=True, blockage_model="A",
                             blockage_self_blocking="portrait")
    elif blockage == "B":
        blockage_args = dict(enable_blockage=True, blockage_model="B",
                             blockage_screen_centers=torch.tensor(SCREEN_CENTERS, **F64),
                             blockage_screen_widths=torch.tensor(SCREEN_WIDTHS, **F64),
                             blockage_screen_heights=torch.tensor(SCREEN_HEIGHTS, **F64))
    else:
        blockage_args = {}
    if model == "uma":
        channel = UMa(CARRIER_FREQUENCY, "low", ut_array, bs_array, direction, **D,
                      **blockage_args)
        extra = {}
    else:
        channel = RMa(CARRIER_FREQUENCY, ut_array, bs_array, direction, **D)
        extra = {"in_car": torch.tensor(IN_CAR)}
    channel.set_topology(
        ut_loc=torch.tensor(UT_LOC, **F64), bs_loc=torch.tensor(BS_LOC, **F64),
        ut_orientations=torch.tensor(UT_ORIENTATIONS, **F64),
        bs_orientations=torch.tensor(BS_ORIENTATIONS, **F64),
        ut_velocities=torch.tensor(UT_VELOCITIES, **F64),
        in_state=torch.tensor(IN_STATE), los=torch.tensor(LOS),
        distance_2d_in=torch.tensor(DISTANCE_2D_IN, **F64), **extra,
    )
    for name in LSP_NAMES:
        setattr(channel._lsp, name, round_to_float32(getattr(channel._lsp, name)))
    recorder = RecordingRays(channel._ray_sampler, torch.Generator().manual_seed(seed))
    channel._ray_sampler = recorder
    a, tau = channel(NUM_TIME_STEPS, SAMPLING_FREQUENCY)

    prefix = f"{model}_{direction}" + (f"_blockage_{blockage.lower()}" if blockage else "")
    out = {f"{prefix}_a": a.numpy(), f"{prefix}_tau": tau.numpy()}
    for name in LSP_NAMES:
        out[f"{prefix}_lsp_{name}"] = getattr(channel._lsp, name).to(torch.float32).numpy()
    for name, value in recorder.recorded.items():
        if value.is_floating_point():
            value = value.to(torch.float16 if name == "phases" else torch.float32)
        out[f"{prefix}_rays_{name}"] = value.numpy()
    return out


def main():
    arrays = {}
    for seed, (model, direction) in enumerate(
        (("uma", "downlink"), ("uma", "uplink"), ("rma", "downlink"))
    ):
        arrays.update(run(model, direction, seed))
    arrays.update(run("uma", "downlink", 3, blockage="A"))
    arrays.update(run("uma", "uplink", 4, blockage="B"))

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "system_level_channel.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()

"""Test vectors for blockage models A and B (TR 38.901 Section 7.6.4).

Writes `fixtures/phy/channel/tr38901/blockage.npz` in double precision on CPU.
Model A draws its blocking regions at random, so the regions Sionna drew are
recorded with the losses they give; the test feeds the same regions to
sionna-rs. Model B is deterministic given its screens. The arrival angles are
random draws, recorded as inputs, partly aimed near the LoS direction so that
the screens are actually hit.

    python tools/fixtures/phy/channel/tr38901/blockage.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.channel.tr38901 import (
    BlockageModelA,
    BlockageModelB,
    InHScenario,
    PanelArray,
    UMaScenario,
    UMiScenario,
)

OUT = Path(__file__).parents[5] / "fixtures" / "phy" / "channel" / "tr38901"
VERSION = {"sionna_version": np.str_(sionna.__version__)}
D = dict(precision="double", device="cpu")
F64 = dict(dtype=torch.float64)
CARRIER_FREQUENCY = 28e9
NUM_CLUSTERS = 12
NUM_RAYS = 20

# One batch example, two base stations, four UTs (the third indoor), with
# rotated UT arrays so that self-blocking depends on the orientation.
BS_LOC = [[[0.0, 0.0, 10.0], [120.0, 40.0, 10.0]]]
UT_LOC = [[[30.0, 10.0, 1.5], [60.0, -25.0, 1.5], [80.0, 45.0, 1.5], [35.0, 14.0, 1.5]]]
UT_ORIENTATIONS = [[[0.4, 0.1, 0.0], [-1.2, 0.0, 0.2], [2.5, -0.1, 0.0], [0.0, 0.0, 0.0]]]
IN_STATE = [[False, False, True, False]]
# InH: everything indoors, BSs on the ceiling.
INH_BS_LOC = [[[10.0, 10.0, 3.0], [50.0, 30.0, 3.0]]]
INH_UT_LOC = [[[12.0, 14.0, 1.0], [30.0, 20.0, 1.5], [45.0, 8.0, 1.2], [14.0, 15.0, 1.0]]]
# Model B screens: a person-sized screen 3 m in front of UT 0 towards BS 0, a
# car beside UT 1, and a wide wall across the path of UT 2 to BS 1.
CENTERS = [[25.0, 8.33, 1.5], [62.0, -21.0, 1.2], [100.0, 42.5, 4.0]]
WIDTHS = [0.5, 4.8, 12.0]
HEIGHTS = [1.7, 1.4, 8.0]


def array():
    return PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                      polarization_type="V", antenna_pattern="omni",
                      carrier_frequency=CARRIER_FREQUENCY, **D)


def set_topology(scenario, ut_loc, bs_loc, in_state):
    ut_loc, bs_loc = torch.tensor(ut_loc, **F64), torch.tensor(bs_loc, **F64)
    scenario.set_topology(
        ut_loc=ut_loc, bs_loc=bs_loc, ut_orientations=torch.tensor(UT_ORIENTATIONS, **F64),
        bs_orientations=torch.zeros(1, bs_loc.shape[1], 3, **F64),
        ut_velocities=torch.zeros(1, ut_loc.shape[1], 3, **F64),
        in_state=torch.tensor(in_state), los=True,
    )
    return scenario


def arrival_angles(scenario, generator, shape):
    """Uniform arrival angles, half of them within 15 deg of the LoS direction."""
    aoa = torch.rand(shape, generator=generator, **F64) * 360.0 - 180.0
    zoa = torch.rand(shape, generator=generator, **F64) * 180.0
    near = torch.rand(shape, generator=generator, **F64) < 0.5
    los_aoa = scenario.los_aoa.reshape(*scenario.los_aoa.shape, *[1] * (len(shape) - 3))
    los_zoa = scenario.los_zoa.reshape(*scenario.los_zoa.shape, *[1] * (len(shape) - 3))
    aoa = torch.where(near, los_aoa + 30.0 * (torch.rand(shape, generator=generator, **F64)
                                              - 0.5), aoa)
    zoa = torch.where(near, los_zoa + 30.0 * (torch.rand(shape, generator=generator, **F64)
                                              - 0.5), zoa)
    return aoa, zoa.clamp(0.0, 180.0)


def model_a(arrays, prefix, scenario, self_blocking, seed):
    torch.manual_seed(seed)
    model = BlockageModelA(scenario, self_blocking=self_blocking, **D)
    model.topology_updated_callback()
    g = torch.Generator().manual_seed(seed)
    shape = (scenario.batch_size, scenario.num_bs, scenario.num_ut, NUM_CLUSTERS)
    aoa, zoa = arrival_angles(scenario, g, shape)
    cluster_loss, los_loss = model(aoa, zoa, scenario.los_aoa, scenario.los_zoa)
    arrays.update({
        f"{prefix}_aoa": aoa.numpy(), f"{prefix}_zoa": zoa.numpy(),
        f"{prefix}_blocker_phi": model._blocker_phi.numpy(),
        f"{prefix}_blocker_x": model._blocker_x.numpy(),
        f"{prefix}_blocker_y": model._blocker_y.numpy(),
        f"{prefix}_matrix_sqrt": model._matrix_sqrt.numpy(),
        f"{prefix}_cluster_loss": cluster_loss.numpy(), f"{prefix}_los_loss": los_loss.numpy(),
    })


def main():
    arrays = {}
    uma = set_topology(UMaScenario(CARRIER_FREQUENCY, "low", array(), array(), "downlink", **D),
                       UT_LOC, BS_LOC, IN_STATE)
    model_a(arrays, "a_uma", uma, "portrait", 0)
    inh = set_topology(InHScenario(CARRIER_FREQUENCY, "open", array(), array(), "downlink", **D),
                       INH_UT_LOC, INH_BS_LOC, [[True] * 4])
    model_a(arrays, "a_inh", inh, "landscape", 1)

    umi = set_topology(UMiScenario(CARRIER_FREQUENCY, "low", array(), array(), "downlink", **D),
                       UT_LOC, BS_LOC, IN_STATE)
    model = BlockageModelB(umi, torch.tensor(CENTERS, **F64), torch.tensor(WIDTHS, **F64),
                           torch.tensor(HEIGHTS, **F64), **D)
    g = torch.Generator().manual_seed(2)
    aoa, zoa = arrival_angles(umi, g, (1, 2, 4, NUM_CLUSTERS, NUM_RAYS))
    ray_loss, los_loss = model(aoa, zoa, umi.los_aoa, umi.los_zoa)
    arrays.update({"b_aoa": aoa.numpy(), "b_zoa": zoa.numpy(),
                   "b_ray_loss": ray_loss.numpy(), "b_los_loss": los_loss.numpy()})

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "blockage.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    blocked = {k: float((v > 0).mean()) for k, v in arrays.items() if "loss" in k}
    print(f"wrote {path}: {len(arrays)} arrays, {path.stat().st_size} bytes; "
          f"blocked share {blocked}")


if __name__ == "__main__":
    main()

"""Test vectors for the UMi and RMa scenarios.

Writes `fixtures/phy/channel/tr38901/umi_rma_scenario.npz` in double precision
on CPU. As for UMa, the topology, the LoS states and the indoor depths are
given, so every array here is deterministic: distances, LSP log-means and
log-stds, the ZOD offset, the LoS probability, the Table 7.5-6 parameters of
each link and the basic path loss (UMi and RMa have no random environment
height). Each scenario is written at a sub-6-GHz and a millimetre-wave carrier.
UMi is also written with wraparound: per-UT virtual BS positions, some moved
by a multiple of the inter-site distance, with the LoS angles.

    python tools/fixtures/phy/channel/tr38901/umi_rma_scenario.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.channel.tr38901 import LSPGenerator, PanelArray, RMaScenario, UMiScenario

OUT = Path(__file__).parents[5] / "fixtures" / "phy" / "channel" / "tr38901"
VERSION = {"sionna_version": np.str_(sionna.__version__)}
D = dict(precision="double", device="cpu")
F64 = dict(dtype=torch.float64)

PARAMS = ("rTau", "zeta", "cASD", "cASA", "cZSA", "cDS", "muXPR", "sigmaXPR",
          "CPhiNLoS", "CThetaNLoS", "muDS", "sigmaDS", "muASD", "muASA", "muZSA",
          "sigmaSF", "muK", "sigmaK", "sigmaZSD", "corrDistDS", "corrDistSF")
SCENARIO_ARRAYS = ("distance_2d", "distance_3d", "distance_2d_out", "distance_3d_in",
                   "lsp_log_mean", "lsp_log_std", "zod_offset", "basic_pathloss",
                   "los_probability")

# Two batch examples, three sectors of one site plus a second site, five UTs.
# The x-y layout is UMa's, scaled to each scenario's cell size; the heights are
# the scenario's own BS height and a mix of UT floors.
XY_BS = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [400.0, 100.0]]
XY_UT = [
    [[80.0, 30.0], [-150.0, 220.0], [300.0, -60.0], [40.0, -200.0], [-90.0, -40.0]],
    [[120.0, 180.0], [-60.0, 90.0], [250.0, 250.0], [-300.0, -150.0], [20.0, 20.0]],
]
H_UT = [[1.5, 9.0, 12.5, 1.5, 6.0], [3.0, 1.5, 12.0, 7.5, 1.5]]
IN_STATE = [[False, True, False, True, False], [True, False, True, False, False]]
LOS = [[[True, False, True, False, True]] * 3 + [[False, True, False, True, True]]] * 2


def topology(scale, h_bs, max_depth):
    bs = [[[x * scale, y * scale, h_bs] for x, y in XY_BS]] * 2
    ut = [[[x * scale, y * scale, h] for (x, y), h in zip(row, hs)]
          for row, hs in zip(XY_UT, H_UT)]
    depth = [[0.5 * max_depth if indoor else 0.0 for indoor in row] for row in IN_STATE]
    return (torch.tensor(ut, **F64), torch.tensor(bs, **F64), torch.tensor(depth, **F64))


def array(carrier_frequency):
    return PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                      polarization_type="V", antenna_pattern="omni",
                      carrier_frequency=carrier_frequency, **D)


def set_topology(scenario, ut_loc, bs_loc, depth, **extra):
    batch_size, num_ut = ut_loc.shape[:2]
    num_bs = bs_loc.shape[1]
    scenario.set_topology(
        ut_loc=ut_loc, bs_loc=bs_loc,
        ut_orientations=torch.zeros(batch_size, num_ut, 3, **F64),
        bs_orientations=torch.zeros(batch_size, num_bs, 3, **F64),
        ut_velocities=torch.zeros(batch_size, num_ut, 3, **F64),
        in_state=torch.tensor(IN_STATE), los=torch.tensor(LOS), distance_2d_in=depth,
        **extra,
    )


def record(arrays, prefix, scenario):
    for name in SCENARIO_ARRAYS:
        arrays[f"{prefix}_{name}"] = getattr(scenario, name).numpy()
    for name in PARAMS:
        arrays[f"{prefix}_param_{name}"] = scenario.get_param(name).numpy()


def main():
    arrays = {}

    # UMi: 10 m base stations, cells of about 200 m.
    ut_loc, bs_loc, depth = topology(0.5, 10.0, 25.0)
    arrays["umi_ut_loc"], arrays["umi_bs_loc"] = ut_loc.numpy(), bs_loc.numpy()
    arrays["umi_distance_2d_in"] = depth.numpy()
    for prefix, fc, o2i_model in (("umi", 3.5e9, "low"), ("umi_mm", 28e9, "high")):
        scenario = UMiScenario(fc, o2i_model, array(fc), array(fc), "uplink", **D)
        set_topology(scenario, ut_loc, bs_loc, depth)
        record(arrays, prefix, scenario)
    # Below 6 GHz the O2I loss is deterministic, so the total path loss is too.
    scenario = UMiScenario(3.5e9, "low", array(3.5e9), array(3.5e9), "uplink", **D)
    set_topology(scenario, ut_loc, bs_loc, depth)
    lsp_generator = LSPGenerator(scenario)
    lsp_generator.topology_updated_callback()
    arrays["umi_pathloss"] = lsp_generator.sample_pathloss().numpy()

    # UMi with wraparound: links seen from virtual BS copies 200 m or 400 m away.
    shift = torch.zeros(2, 4, 5, 3, **F64)
    shift[0, 3, 1, 0], shift[0, 0, 4, 1], shift[1, 1, 2, :2] = -400.0, 200.0, -200.0
    virtual = bs_loc.unsqueeze(2).expand(-1, -1, 5, -1) + shift
    arrays["umi_wrap_bs_virtual_loc"] = virtual.numpy()
    scenario = UMiScenario(3.5e9, "low", array(3.5e9), array(3.5e9), "uplink", **D)
    set_topology(scenario, ut_loc, bs_loc, depth, bs_virtual_loc=virtual)
    record(arrays, "umi_wrap", scenario)
    for name in ("los_aoa", "los_aod", "los_zoa", "los_zod"):
        arrays[f"umi_wrap_{name}"] = getattr(scenario, name).numpy()

    # RMa: 35 m base stations, cells of about 1.7 km.
    ut_loc, bs_loc, depth = topology(4.0, 35.0, 10.0)
    arrays["rma_ut_loc"], arrays["rma_bs_loc"] = ut_loc.numpy(), bs_loc.numpy()
    arrays["rma_distance_2d_in"] = depth.numpy()
    for prefix, fc, width, height in (("rma", 3.5e9, 20.0, 5.0), ("rma_mm", 28e9, 35.0, 12.0)):
        scenario = RMaScenario(fc, array(fc), array(fc), "downlink",
                               average_street_width=width, average_building_height=height, **D)
        set_topology(scenario, ut_loc, bs_loc, depth)
        record(arrays, prefix, scenario)
        arrays[f"{prefix}_in_car_default"] = scenario.in_car.numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "umi_rma_scenario.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays")


if __name__ == "__main__":
    main()

"""Test vectors for the UMa scenario, the LSP correlations and the cluster mask.

Writes `fixtures/phy/channel/tr38901/uma_scenario.npz` in double precision on
CPU. The topology, the LoS states and the indoor depths are all given, so every
array here is deterministic: distances, LoS angles, LSP log-means and log-stds,
the ZOD offset, the LoS probability, the Table 7.5-6 parameters of each link,
the basic path loss, the two LSP correlation factors and the cluster mask.

All UTs are below 13 m, which pins the effective environment height of
Table 7.4.1-1 to 1 m and so makes the path loss deterministic too. The LSPs and
the rays themselves are random, and are tested by their statistics instead.

    python tools/fixtures/phy/channel/tr38901/uma_scenario.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.channel.tr38901 import LSPGenerator, PanelArray, RaysGenerator, UMaScenario

OUT = Path(__file__).parents[5] / "fixtures" / "phy" / "channel" / "tr38901"
VERSION = {"sionna_version": np.str_(sionna.__version__)}
D = dict(precision="double", device="cpu")
F64 = dict(dtype=torch.float64)

CARRIER_FREQUENCY = 3.5e9
# The parameters of Table 7.5-6 that `get_param` reads for each link state.
PARAMS = ("rTau", "zeta", "cASD", "cASA", "cZSA", "cDS", "muXPR", "sigmaXPR",
          "CPhiNLoS", "CThetaNLoS", "muDS", "sigmaDS", "muASD", "muASA", "muZSA",
          "sigmaSF", "muK", "sigmaK", "corrDistDS", "corrDistSF")

# Two batch examples, three sectors of one site plus a second site, five UTs.
BS_LOC = [[[0.0, 0.0, 25.0], [0.0, 0.0, 25.0], [0.0, 0.0, 25.0], [400.0, 100.0, 25.0]]] * 2
UT_LOC = [
    [[80.0, 30.0, 1.5], [-150.0, 220.0, 9.0], [300.0, -60.0, 12.5],
     [40.0, -200.0, 1.5], [-90.0, -40.0, 6.0]],
    [[120.0, 180.0, 3.0], [-60.0, 90.0, 1.5], [250.0, 250.0, 12.0],
     [-300.0, -150.0, 7.5], [20.0, 20.0, 1.5]],
]
# A mix of indoor and outdoor UTs, and of LoS and NLoS links, so that all three
# columns of the parameter tables are exercised.
IN_STATE = [[False, True, False, True, False], [True, False, True, False, False]]
DISTANCE_2D_IN = [[0.0, 12.5, 0.0, 3.25, 0.0], [21.0, 0.0, 7.75, 0.0, 0.0]]
LOS = [[[True, False, True, False, True]] * 3 + [[False, True, False, True, True]]] * 2


def main():
    arrays = {}
    ut_array = PanelArray(num_rows_per_panel=1, num_cols_per_panel=1,
                          polarization="single", polarization_type="V",
                          antenna_pattern="omni", carrier_frequency=CARRIER_FREQUENCY, **D)
    bs_array = PanelArray(num_rows_per_panel=2, num_cols_per_panel=2,
                          polarization="dual", polarization_type="VH",
                          antenna_pattern="38.901", carrier_frequency=CARRIER_FREQUENCY, **D)
    scenario = UMaScenario(CARRIER_FREQUENCY, "low", ut_array, bs_array, "uplink", **D)

    ut_loc = torch.tensor(UT_LOC, **F64)
    bs_loc = torch.tensor(BS_LOC, **F64)
    batch_size, num_ut = ut_loc.shape[:2]
    num_bs = bs_loc.shape[1]
    arrays["ut_loc"], arrays["bs_loc"] = ut_loc.numpy(), bs_loc.numpy()

    ut_orientations = torch.zeros(batch_size, num_ut, 3, **F64)
    bs_orientations = torch.zeros(batch_size, num_bs, 3, **F64)
    ut_velocities = torch.zeros(batch_size, num_ut, 3, **F64)
    scenario.set_topology(
        ut_loc=ut_loc, bs_loc=bs_loc, ut_orientations=ut_orientations,
        bs_orientations=bs_orientations, ut_velocities=ut_velocities,
        in_state=torch.tensor(IN_STATE), los=torch.tensor(LOS),
        distance_2d_in=torch.tensor(DISTANCE_2D_IN, **F64),
    )

    for name in ("distance_2d", "distance_3d", "distance_2d_in", "distance_2d_out",
                 "distance_3d_in", "distance_3d_out", "matrix_ut_distance_2d",
                 "los_aod", "los_aoa", "los_zod", "los_zoa", "lsp_log_mean",
                 "lsp_log_std", "zod_offset", "basic_pathloss", "los_probability"):
        arrays[name] = getattr(scenario, name).numpy()
    arrays["los"] = scenario.los.numpy()
    arrays["bs_site_representatives"] = scenario.bs_site_representatives.numpy()
    for name in PARAMS:
        arrays[f"param_{name}"] = scenario.get_param(name).numpy()

    lsp_generator = LSPGenerator(scenario)
    lsp_generator.topology_updated_callback()
    arrays["cross_lsp_sqrt"] = lsp_generator._cross_lsp_correlation_matrix_sqrt.numpy()
    arrays["spatial_lsp_sqrt"] = lsp_generator._spatial_lsp_correlation_matrix_sqrt.numpy()

    rays_generator = RaysGenerator(scenario)
    rays_generator.topology_updated_callback()
    arrays["cluster_mask"] = rays_generator._cluster_mask.numpy()

    # Below 6 GHz UMa keeps the fixed 20 dB wall of Table 7.4.3-3, so the O2I
    # penetration loss is deterministic and the path loss can be checked whole.
    arrays["o2i_loss"] = lsp_generator._o2i_low_loss().numpy()
    arrays["pathloss"] = lsp_generator.sample_pathloss().numpy()

    # A millimetre-wave carrier, above the 6 GHz clip and on the modern O2I
    # model, whose penetration loss has a random term and is left out here.
    mmwave = PanelArray(num_rows_per_panel=1, num_cols_per_panel=1,
                        polarization="single", polarization_type="V",
                        antenna_pattern="omni", carrier_frequency=28e9, **D)
    scenario_mm = UMaScenario(28e9, "high", mmwave, mmwave, "downlink", **D)
    scenario_mm.set_topology(
        ut_loc=ut_loc, bs_loc=bs_loc, ut_orientations=ut_orientations,
        bs_orientations=bs_orientations, ut_velocities=ut_velocities,
        in_state=torch.tensor(IN_STATE), los=torch.tensor(LOS),
        distance_2d_in=torch.tensor(DISTANCE_2D_IN, **F64),
    )
    for name in ("lsp_log_mean", "lsp_log_std", "zod_offset", "basic_pathloss"):
        arrays[f"mm_{name}"] = getattr(scenario_mm, name).numpy()
    for name in PARAMS:
        arrays[f"mm_param_{name}"] = scenario_mm.get_param(name).numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "uma_scenario.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays")


if __name__ == "__main__":
    main()

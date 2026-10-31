"""Test vectors for the InH and InF scenarios.

Writes `fixtures/phy/channel/tr38901/inh_inf_scenario.npz` in double precision
on CPU. The topology and the LoS states are given, so every array here is
deterministic: the indoor distances, the LSP log-means and log-stds, the ZOD
offset, the LoS probability, the Table 7.5-6 parameters of each link and the
basic path loss. InH is written for both office variants, InF for all five
sub-scenarios, each at a sub-6-GHz and a millimetre-wave carrier. For one of
each, the LSP correlation factors and the cluster mask are written too, since
indoor scenarios pick their parameter columns differently.

    python tools/fixtures/phy/channel/tr38901/inh_inf_scenario.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.channel.tr38901 import (
    InFScenario,
    InHScenario,
    LSPGenerator,
    PanelArray,
    RaysGenerator,
)

OUT = Path(__file__).parents[5] / "fixtures" / "phy" / "channel" / "tr38901"
VERSION = {"sionna_version": np.str_(sionna.__version__)}
D = dict(precision="double", device="cpu")
F64 = dict(dtype=torch.float64)

PARAMS = ("rTau", "zeta", "cASD", "cASA", "cZSA", "cDS", "muXPR", "sigmaXPR",
          "CPhiNLoS", "CThetaNLoS", "corrDistDS", "corrDistSF")
INH_PARAMS = PARAMS + ("muDS", "sigmaDS", "muASD", "muASA", "muZSA", "sigmaSF", "muK", "sigmaK")
SCENARIO_ARRAYS = ("distance_2d", "distance_3d", "distance_2d_in", "distance_2d_out",
                   "distance_3d_in", "lsp_log_mean", "lsp_log_std", "zod_offset",
                   "basic_pathloss", "los_probability", "ut_spatial_region_ids")

# Two batch examples, two ceiling- or wall-mounted BSs, five UTs on the floor.
XY_BS = [[20.0, 15.0], [90.0, 35.0]]
XY_UT = [
    [[22.0, 16.0], [40.0, 30.0], [70.0, 5.0], [110.0, 45.0], [5.0, 48.0]],
    [[60.0, 25.0], [25.0, 10.0], [100.0, 20.0], [15.0, 40.0], [85.0, 33.0]],
]
H_UT = [[1.0, 1.5, 1.2, 1.5, 1.0], [1.5, 1.0, 1.5, 1.3, 1.0]]
LOS = [[[True, False, True, False, True], [False, True, False, True, False]]] * 2
# HH is LoS-only.
LOS_HH = [[[True] * 5] * 2] * 2
# InF base stations: below the clutter for SL/DL, above it otherwise.
H_BS = {"inh": 3.0, "sl": 1.5, "dl": 1.5, "sh": 8.0, "dh": 8.0, "hh": 8.0}


def topology(h_bs):
    bs = [[[x, y, h_bs] for x, y in XY_BS]] * 2
    ut = [[[x, y, h] for (x, y), h in zip(row, hs)] for row, hs in zip(XY_UT, H_UT)]
    return torch.tensor(ut, **F64), torch.tensor(bs, **F64)


def array(carrier_frequency):
    return PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                      polarization_type="V", antenna_pattern="omni",
                      carrier_frequency=carrier_frequency, **D)


def set_topology(scenario, h_bs, los):
    ut_loc, bs_loc = topology(h_bs)
    batch_size, num_ut = ut_loc.shape[:2]
    num_bs = bs_loc.shape[1]
    scenario.set_topology(
        ut_loc=ut_loc, bs_loc=bs_loc,
        ut_orientations=torch.zeros(batch_size, num_ut, 3, **F64),
        bs_orientations=torch.zeros(batch_size, num_bs, 3, **F64),
        ut_velocities=torch.zeros(batch_size, num_ut, 3, **F64),
        in_state=torch.ones(batch_size, num_ut, dtype=torch.bool), los=torch.tensor(los),
    )


def record(arrays, prefix, scenario, params):
    for name in SCENARIO_ARRAYS:
        arrays[f"{prefix}_{name}"] = getattr(scenario, name).numpy()
    arrays[f"{prefix}_los"] = scenario.los.numpy()
    for name in params:
        arrays[f"{prefix}_param_{name}"] = scenario.get_param(name).numpy()


def record_generators(arrays, prefix, scenario):
    lsp_generator = LSPGenerator(scenario)
    lsp_generator.topology_updated_callback()
    arrays[f"{prefix}_cross_lsp_sqrt"] = lsp_generator._cross_lsp_correlation_matrix_sqrt.numpy()
    arrays[f"{prefix}_spatial_lsp_sqrt"] = (
        lsp_generator._spatial_lsp_correlation_matrix_sqrt.numpy())
    arrays[f"{prefix}_pathloss"] = lsp_generator.sample_pathloss().numpy()
    rays_generator = RaysGenerator(scenario)
    rays_generator.topology_updated_callback()
    arrays[f"{prefix}_cluster_mask"] = rays_generator._cluster_mask.numpy()


def main():
    arrays = {"xy_bs": np.array(XY_BS), "xy_ut": np.array(XY_UT), "h_ut": np.array(H_UT)}

    for fc, tag in ((3.5e9, ""), (28e9, "_mm")):
        for variant in ("open", "mixed"):
            scenario = InHScenario(fc, variant, array(fc), array(fc), "downlink", **D)
            set_topology(scenario, H_BS["inh"], LOS)
            record(arrays, f"inh_{variant}{tag}", scenario, INH_PARAMS)
            if variant == "open" and not tag:
                record_generators(arrays, "inh_open", scenario)

        for sub in ("sl", "dl", "sh", "dh", "hh"):
            scenario = InFScenario(fc, sub.upper(), array(fc), array(fc), "uplink", **D)
            set_topology(scenario, H_BS[sub], LOS_HH if sub == "hh" else LOS)
            record(arrays, f"inf_{sub}{tag}", scenario, PARAMS)
            if sub == "dh" and not tag:
                record_generators(arrays, "inf_dh", scenario)

    # A custom hall and clutter, to check they are not ignored.
    scenario = InFScenario(28e9, "DH", array(28e9), array(28e9), "uplink",
                           hall_dimensions=(80.0, 50.0, 6.0), clutter_density=0.4,
                           clutter_size=3.0, clutter_height=4.0, **D)
    set_topology(scenario, H_BS["dh"], LOS)
    record(arrays, "inf_custom", scenario, PARAMS)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "inh_inf_scenario.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()

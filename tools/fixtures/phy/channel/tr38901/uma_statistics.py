"""Moments of Sionna 2.2.1's UMa LSPs and rays, for statistical comparison.

Writes `fixtures/phy/channel/tr38901/uma_statistics.npz` in double precision on
CPU. The LSPs and the rays are random, and this project's RNG is not Sionna's,
so they are compared by their statistics: the mean, the standard deviation and
the cross-correlation of the seven LSPs in the log domain, the mean and spread
of the cluster delays and powers, and the power-weighted circular moments of
the ray angles. Each array is averaged over `BATCH_SIZE * NUM_DRAWS`
realisations of one fixed topology.

Angles are summarised by the mean of their sine and cosine, which a wrap at
+/-180 degrees leaves alone, and the resultant length of that pair measures how
widely the rays spread.

    python tools/fixtures/phy/channel/tr38901/uma_statistics.py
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

CARRIER_FREQUENCY = 28e9
BATCH_SIZE = 256
NUM_DRAWS = 40
SEED = 8125
ANGLES = ("aoa", "aod", "zoa", "zod")

# One base station and four UTs, one per link state: LoS outdoor, NLoS outdoor,
# LoS indoor (so O2I, with its outdoor hop in LoS) and NLoS indoor.
BS_LOC = [[0.0, 0.0, 25.0]]
UT_LOC = [[-100.0, 40.0, 1.5], [-260.0, 180.0, 1.5],
          [-60.0, -150.0, 1.5], [-310.0, 90.0, 1.5]]
IN_STATE = [False, False, True, True]
LOS = [[True, False, True, False]]
DISTANCE_2D_IN = [0.0, 0.0, 14.0, 6.0]


def main():
    torch.manual_seed(SEED)
    array = PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                       polarization_type="V", antenna_pattern="omni",
                       carrier_frequency=CARRIER_FREQUENCY, **D)
    scenario = UMaScenario(CARRIER_FREQUENCY, "low", array, array, "uplink", **D)

    num_ut, num_bs = len(UT_LOC), len(BS_LOC)
    scenario.set_topology(
        ut_loc=torch.tensor([UT_LOC] * BATCH_SIZE, **F64),
        bs_loc=torch.tensor([BS_LOC] * BATCH_SIZE, **F64),
        ut_orientations=torch.zeros(BATCH_SIZE, num_ut, 3, **F64),
        bs_orientations=torch.zeros(BATCH_SIZE, num_bs, 3, **F64),
        ut_velocities=torch.zeros(BATCH_SIZE, num_ut, 3, **F64),
        in_state=torch.tensor([IN_STATE] * BATCH_SIZE),
        los=torch.tensor([LOS] * BATCH_SIZE),
        distance_2d_in=torch.tensor([DISTANCE_2D_IN] * BATCH_SIZE, **F64),
    )
    lsp_generator = LSPGenerator(scenario)
    lsp_generator.topology_updated_callback()
    rays_generator = RaysGenerator(scenario)
    rays_generator.topology_updated_callback()

    arrays = {"lsp_log_mean": scenario.lsp_log_mean[0].numpy(),
              "lsp_log_std": scenario.lsp_log_std[0].numpy()}
    arrays.update(draw_moments(lsp_generator, rays_generator))

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "uma_statistics.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays over {BATCH_SIZE * NUM_DRAWS} realisations")


def draw_moments(lsp_generator, rays_generator) -> dict:
    """The moments over `NUM_DRAWS` batches of realisations."""
    totals: dict[str, torch.Tensor] = {}
    for _ in range(NUM_DRAWS):
        lsp = lsp_generator()
        log_lsp = torch.log10(torch.stack(
            [lsp.ds, lsp.asd, lsp.asa, lsp.sf, lsp.k_factor, lsp.zsa, lsp.zsd], dim=-1
        ))
        _accumulate(totals, "lsp", log_lsp.sum(dim=0))
        _accumulate(totals, "lsp_outer",
                    (log_lsp.unsqueeze(-1) * log_lsp.unsqueeze(-2)).sum(dim=0))

        rays = rays_generator(lsp)
        _accumulate(totals, "delays", rays.delays.sum(dim=0))
        _accumulate(totals, "delays_sq", (rays.delays**2).sum(dim=0))
        _accumulate(totals, "powers", rays.powers.sum(dim=0))
        _accumulate(totals, "powers_sq", (rays.powers**2).sum(dim=0))

        # Weight each ray by its cluster's power, which drops the clusters the
        # link does not have along with the ones pruned at 25 dB.
        weight = rays.powers.unsqueeze(-1) / rays.aoa.shape[-1]
        _accumulate(totals, "weight", weight.expand_as(rays.aoa).sum(dim=(0, 3, 4)))
        for name in ANGLES:
            angle = getattr(rays, name)
            _accumulate(totals, name + "_sin", (weight * torch.sin(angle)).sum(dim=(0, 3, 4)))
            _accumulate(totals, name + "_cos", (weight * torch.cos(angle)).sum(dim=(0, 3, 4)))
        log_xpr = torch.log10(rays.xpr)
        _accumulate(totals, "log_xpr", (weight * log_xpr).sum(dim=(0, 3, 4)))
        _accumulate(totals, "log_xpr_sq", (weight * log_xpr**2).sum(dim=(0, 3, 4)))

    count = BATCH_SIZE * NUM_DRAWS
    mean = totals["lsp"] / count
    covariance = totals["lsp_outer"] / count - mean.unsqueeze(-1) * mean.unsqueeze(-2)
    std = torch.sqrt(torch.diagonal(covariance, dim1=-2, dim2=-1))
    out = {
        "log_lsp_mean": mean.numpy(),
        "log_lsp_std": std.numpy(),
        "log_lsp_corr": (covariance / (std.unsqueeze(-1) * std.unsqueeze(-2))).numpy(),
    }
    for name in ("delays", "powers"):
        cluster_mean = totals[name] / count
        out[f"{name}_mean"] = cluster_mean.numpy()
        out[f"{name}_std"] = torch.sqrt(totals[name + "_sq"] / count - cluster_mean**2).numpy()

    weight = totals["weight"]
    for name in ANGLES:
        out[f"{name}_sin"] = (totals[name + "_sin"] / weight).numpy()
        out[f"{name}_cos"] = (totals[name + "_cos"] / weight).numpy()
    xpr_mean = totals["log_xpr"] / weight
    out["log_xpr_mean"] = xpr_mean.numpy()
    out["log_xpr_std"] = torch.sqrt(totals["log_xpr_sq"] / weight - xpr_mean**2).numpy()
    return out


def _accumulate(totals: dict, name: str, value: torch.Tensor) -> None:
    totals[name] = value.clone() if name not in totals else totals[name] + value


if __name__ == "__main__":
    main()

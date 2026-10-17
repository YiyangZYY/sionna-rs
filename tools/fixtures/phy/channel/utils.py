"""Test vectors for the rest of `phy/channel/utils`, from Sionna 2.2.1.

Writes `fixtures/phy/channel/utils.npz` in double precision on CPU:
- `time_to_ofdm_channel`, `ofdm_to_time_channel`, `time_to_doppler_channel`
  and `ofdm_to_delay_doppler_channel`;
- `deg_2_rad`, `rad_2_deg` and `wrap_angle_0_360`;
- `exp_corr_mat` and `one_ring_corr_mat` (scalar and batched arguments);
- `set_3gpp_scenario_parameters` for every scenario, `relocate_uts`, and the
  deterministic BS location and orientation of `gen_single_sector_topology`.

    python tools/fixtures/phy/channel/utils.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.channel import (
    deg_2_rad,
    exp_corr_mat,
    gen_single_sector_topology,
    ofdm_to_delay_doppler_channel,
    ofdm_to_time_channel,
    one_ring_corr_mat,
    rad_2_deg,
    relocate_uts,
    set_3gpp_scenario_parameters,
    time_to_doppler_channel,
    time_to_ofdm_channel,
    wrap_angle_0_360,
)
from sionna.phy.ofdm import ResourceGrid

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "channel"
VERSION = {"sionna_version": np.str_(sionna.__version__)}
SCENARIOS = ("umi", "uma", "rma", "umi-calibration", "uma-calibration")
D = dict(precision="double", device="cpu")


def crandn(shape, gen):
    r = torch.randn(shape, generator=gen, dtype=torch.float64)
    i = torch.randn(shape, generator=gen, dtype=torch.float64)
    return torch.complex(r, i)


def main():
    gen = torch.Generator().manual_seed(303)
    arrays = {}

    # Discrete taps -> OFDM: 3 symbols, fft 16, cp 4, lags -2..5.
    rg = ResourceGrid(num_ofdm_symbols=3, fft_size=16, subcarrier_spacing=30e3,
                      cyclic_prefix_length=4, **D)
    l_min, l_max = -2, 5
    h_t = crandn((2, 3, rg.num_time_samples, l_max - l_min + 1), gen)
    arrays["t2f_h_t"] = h_t.numpy()
    arrays["t2f_h_f"] = time_to_ofdm_channel(h_t, rg, l_min).numpy()

    # OFDM -> taps -> delay-Doppler.
    h_f = crandn((2, 6, 16), gen)
    arrays["f2t_h_f"] = h_f.numpy()
    arrays["f2t_all"] = ofdm_to_time_channel(h_f).numpy()
    arrays["f2t_win"] = ofdm_to_time_channel(h_f, -3, 7).numpy()
    arrays["t2d"] = time_to_doppler_channel(h_t).numpy()
    arrays["f2dd"] = ofdm_to_delay_doppler_channel(h_f, -3, 7).numpy()

    # Angles.
    ang = torch.tensor([-450.0, -90.0, 0.0, 33.3, 359.9, 360.0, 725.5], dtype=torch.float64)
    arrays["ang"] = ang.numpy()
    arrays["ang_rad"] = deg_2_rad(ang).numpy()
    arrays["ang_deg"] = rad_2_deg(ang).numpy()
    arrays["ang_wrap"] = wrap_angle_0_360(ang).numpy()

    # Correlation matrices.
    arrays["exp_scalar"] = exp_corr_mat(0.7, 5, **D).numpy()
    arrays["exp_zero"] = exp_corr_mat(0.0, 4, **D).numpy()
    a = torch.tensor([[0.3 + 0.4j, -0.5j], [0.9, 0.0]], dtype=torch.complex128)
    arrays["exp_a"] = a.numpy()
    arrays["exp_batch"] = exp_corr_mat(a, 6, **D).numpy()
    arrays["ring_scalar"] = one_ring_corr_mat(30.0, 8, **D).numpy()
    phi = torch.tensor([[-60.0, 0.0, 45.0], [10.0, 80.0, -15.0]], dtype=torch.float64)
    arrays["ring_phi"] = phi.numpy()
    arrays["ring_batch"] = one_ring_corr_mat(phi, 6, d_h=0.7, sigma_phi_deg=10.0, **D).numpy()

    # Scenario defaults, and one call that overrides every value.
    for s in SCENARIOS:
        arrays[f"params_{s}"] = torch.stack(set_3gpp_scenario_parameters(s, **D)).numpy()
    custom = (20.0, 300.0, 12.0, 1.0, 22.5, 0.3, 1.0, 9.0)
    arrays["params_custom"] = torch.stack(set_3gpp_scenario_parameters("uma", *custom, **D)).numpy()

    # Rotation and translation of UT positions.
    ut = torch.rand((2, 5, 2), generator=gen, dtype=torch.float64) * 100
    sector = torch.tensor([[0, 1, 2, 1, 0], [2, 2, 0, 1, 1]], dtype=torch.int32)
    cell = torch.rand((2, 5, 2), generator=gen, dtype=torch.float64) * 500
    arrays["reloc_ut"] = ut.numpy()
    arrays["reloc_sector"] = sector.numpy()
    arrays["reloc_cell"] = cell.numpy()
    arrays["reloc_out"] = relocate_uts(ut, sector, cell).numpy()

    # BS location and orientation (deterministic) for each scenario.
    for s in SCENARIOS:
        _, bs_loc, _, bs_ori, _, _ = gen_single_sector_topology(3, 4, s, **D)
        arrays[f"bs_loc_{s}"], arrays[f"bs_ori_{s}"] = bs_loc.numpy(), bs_ori.numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "utils.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays")


if __name__ == "__main__":
    main()

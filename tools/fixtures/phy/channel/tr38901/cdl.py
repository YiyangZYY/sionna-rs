"""Test vectors for `phy/channel/tr38901/{antenna,channel_coefficients,cdl}`, from Sionna 2.2.1.

Writes `fixtures/phy/channel/tr38901/cdl.npz` in double precision on CPU:
- `AntennaElement` field patterns (`omni`, `38.901`, `38.901-handheld`);
- `PanelArray` element positions and polarization indices;
- Deterministic `ChannelCoefficientsGenerator` outputs (NLoS and LoS) for
  dual-pol arrays with non-trivial 3D orientations and velocity;
- `CDL` A–E delays, powers, K-factors, and ray angles (downlink and uplink).

    python tools/fixtures/phy/channel/tr38901/cdl.py
"""

import math
from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.channel.tr38901 import (
    CDL,
    AntennaElement,
    ChannelCoefficientsGenerator,
    PanelArray,
    Rays,
    Topology,
)

OUT = Path(__file__).parents[5] / "fixtures" / "phy" / "channel" / "tr38901"
VERSION = {"sionna_version": np.str_(sionna.__version__)}


def main():
    gen = torch.Generator().manual_seed(303)
    arrays = {}

    # 1. AntennaElement field patterns
    theta = torch.linspace(0.1, math.pi - 0.1, 13, dtype=torch.float64)
    phi = torch.linspace(-math.pi + 0.1, math.pi - 0.1, 13, dtype=torch.float64)
    arrays["ant_theta"] = theta.numpy()
    arrays["ant_phi"] = phi.numpy()
    for pat, slant in [("omni", 0.0), ("38.901", -math.pi / 4), ("38.901-handheld", math.pi / 3)]:
        el = AntennaElement(pat, slant_angle=slant, precision="double", device="cpu")
        ft, fp = el.field(theta, phi)
        key = pat.replace(".", "_").replace("-", "_")
        arrays[f"ant_{key}_ft"] = ft.numpy()
        arrays[f"ant_{key}_fp"] = fp.numpy()

    # 2. PanelArray geometry (2x2 panels of 2x2 dual-pol cross elements)
    fc = 3.5e9
    pa = PanelArray(
        num_rows_per_panel=2, num_cols_per_panel=2,
        polarization="dual", polarization_type="cross",
        antenna_pattern="38.901", carrier_frequency=fc,
        num_rows=2, num_cols=2,
        panel_vertical_spacing=2.0, panel_horizontal_spacing=2.5,
        precision="double", device="cpu",
    )
    arrays["pa_ant_pos"] = pa.ant_pos.numpy()
    arrays["pa_ind_pol1"] = pa.ant_ind_pol1.numpy()
    arrays["pa_ind_pol2"] = pa.ant_ind_pol2.numpy()

    # 3. Deterministic ChannelCoefficientsGenerator (NLoS + LoS)
    tx_arr = PanelArray(1, 2, "dual", "cross", "38.901", fc, precision="double", device="cpu")
    rx_arr = PanelArray(2, 1, "dual", "VH", "38.901-handheld", fc, precision="double", device="cpu")
    cir_gen = ChannelCoefficientsGenerator(fc, tx_arr, rx_arr, subclustering=False,
                                           precision="double", device="cpu")
    B, n_tx, n_rx, C, R, T = 2, 1, 1, 4, 20, 5
    delays = torch.sort(torch.rand((B, n_tx, n_rx, C), generator=gen, dtype=torch.float64), dim=-1).values * 1e-6
    delays[..., 0] = 0.0
    powers = torch.rand((B, n_tx, n_rx, C), generator=gen, dtype=torch.float64) + 0.1
    powers = powers / powers.sum(dim=-1, keepdim=True)
    aoa = torch.rand((B, n_tx, n_rx, C, R), generator=gen, dtype=torch.float64) * 2 * math.pi - math.pi
    aod = torch.rand((B, n_tx, n_rx, C, R), generator=gen, dtype=torch.float64) * 2 * math.pi - math.pi
    zoa = torch.rand((B, n_tx, n_rx, C, R), generator=gen, dtype=torch.float64) * (math.pi - 0.2) + 0.1
    zod = torch.rand((B, n_tx, n_rx, C, R), generator=gen, dtype=torch.float64) * (math.pi - 0.2) + 0.1
    xpr = torch.full((B, n_tx, n_rx, C, R), 10.0, dtype=torch.float64)
    phases = torch.rand((B, n_tx, n_rx, C, R, 4), generator=gen, dtype=torch.float64) * 2 * math.pi - math.pi
    rays = Rays(delays=delays, powers=powers, aoa=aoa, aod=aod, zoa=zoa, zod=zod, xpr=xpr)
    rays.phases = phases

    vel = torch.randn((B, 1, 3), generator=gen, dtype=torch.float64) * 10.0
    tx_ori = torch.tensor([[[0.3, 0.15, -0.2]], [[-0.5, 0.25, 0.4]]], dtype=torch.float64)
    rx_ori = torch.tensor([[[2.1, -0.3, 0.5]], [[1.0, 0.4, -0.6]]], dtype=torch.float64)
    los_aoa = torch.tensor([[[0.4]], [[-0.7]]], dtype=torch.float64)
    los_aod = torch.tensor([[[-0.2]], [[0.9]]], dtype=torch.float64)
    los_zoa = torch.tensor([[[1.3]], [[1.7]]], dtype=torch.float64)
    los_zod = torch.tensor([[[1.6]], [[1.2]]], dtype=torch.float64)
    dist3d = torch.tensor([[[50.0]], [[120.0]]], dtype=torch.float64)
    k_factor = torch.tensor([[[5.0]], [[10.0]]], dtype=torch.float64)

    for tag, is_los in [("nlos", False), ("los", True)]:
        topo = Topology(
            velocities=vel, moving_end="rx",
            los_aoa=los_aoa, los_aod=los_aod, los_zoa=los_zoa, los_zod=los_zod,
            los=torch.full((B, 1, 1), is_los, dtype=torch.bool),
            distance_3d=dist3d, tx_orientations=tx_ori, rx_orientations=rx_ori,
        )
        h, d = cir_gen(num_time_samples=T, sampling_frequency=15e3,
                       k_factor=k_factor, rays=rays, topology=topo)
        arrays[f"cc_{tag}_h"] = h.numpy()
        arrays[f"cc_{tag}_d"] = d.numpy()

    arrays.update({
        "cc_delays": delays.numpy(), "cc_powers": powers.numpy(),
        "cc_aoa": aoa.numpy(), "cc_aod": aod.numpy(),
        "cc_zoa": zoa.numpy(), "cc_zod": zod.numpy(),
        "cc_xpr": xpr.numpy(), "cc_phases": phases.numpy(),
        "cc_vel": vel.numpy(), "cc_tx_ori": tx_ori.numpy(), "cc_rx_ori": rx_ori.numpy(),
        "cc_los_aoa": los_aoa.numpy(), "cc_los_aod": los_aod.numpy(),
        "cc_los_zoa": los_zoa.numpy(), "cc_los_zod": los_zod.numpy(),
        "cc_dist3d": dist3d.numpy(), "cc_k_factor": k_factor.numpy(),
    })

    # 4. CDL profiles A-E (downlink & uplink)
    ut_arr = PanelArray(1, 1, "single", "V", "omni", fc, precision="double", device="cpu")
    bs_arr = PanelArray(1, 1, "single", "V", "omni", fc, precision="double", device="cpu")
    for m in ("A", "B", "C", "D", "E"):
        for direction in ("downlink", "uplink"):
            cdl = CDL(m, delay_spread=100e-9, carrier_frequency=fc,
                      ut_array=ut_arr, bs_array=bs_arr, direction=direction,
                      precision="double", device="cpu")
            p = f"cdl_{m}_{direction}"
            arrays[f"{p}_delays"] = cdl._delays.numpy()
            arrays[f"{p}_powers"] = cdl._powers.numpy()
            arrays[f"{p}_k_factor"] = np.float64(cdl._k_factor.item())
            arrays[f"{p}_aod"] = cdl._aod.numpy()
            arrays[f"{p}_aoa"] = cdl._aoa.numpy()
            arrays[f"{p}_zod"] = cdl._zod.numpy()
            arrays[f"{p}_zoa"] = cdl._zoa.numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "cdl.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays")


if __name__ == "__main__":
    main()

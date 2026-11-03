"""Test vectors for the discrete and optical channels and the 38.901 metrics.

Writes `fixtures/phy/channel/discrete_optical_metrics.npz` in double
precision on CPU:
- the LLRs the discrete channels give for each received value, which are
  deterministic (the error draws are tested by their rates instead);
- `SSFM` without amplification, which is deterministic: fixed steps with and
  without a window, Manakov, and the adaptive solver;
- `EDFA` at unit gain, which adds no noise;
- the 38.901 delay and angle spreads of one UMa `RaysGenerator` draw (the
  rays and LSPs are recorded as inputs), and `prb_singular_values`.

    python tools/fixtures/phy/channel/discrete_optical_metrics.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.channel import (
    BinaryErasureChannel,
    BinaryMemorylessChannel,
    BinarySymmetricChannel,
    BinaryZChannel,
)
from sionna.phy.channel.optical import EDFA, SSFM
from sionna.phy.channel.tr38901 import (
    LSPGenerator,
    PanelArray,
    RaysGenerator,
    UMaScenario,
    angular_spreads_from_rays,
    delay_spread_from_rays,
    prb_singular_values,
)

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "channel"
VERSION = {"sionna_version": np.str_(sionna.__version__)}
D = dict(precision="double", device="cpu")
F64 = dict(dtype=torch.float64)


def discrete(arrays):
    # The flips are random, but each received value always maps to the same
    # LLR, so the outputs of many bits hold every LLR the channel can give.
    torch.manual_seed(0)
    x = (torch.rand(4000) < 0.5).to(torch.float64)
    arrays["discrete_x"] = x.numpy()
    for name, channel, pb in (
        ("bmc", BinaryMemorylessChannel(return_llrs=True, llr_max=50.0, **D), (0.1, 0.3)),
        ("bsc", BinarySymmetricChannel(return_llrs=True, **D), 0.2),
        ("z", BinaryZChannel(return_llrs=True, **D), 0.25),
        ("bec", BinaryErasureChannel(return_llrs=True, llr_max=20.0, **D), 0.3),
    ):
        pb = torch.tensor(pb, **F64)
        arrays[f"{name}_llr"] = channel(x, pb).numpy()


def optical(arrays):
    g = torch.Generator().manual_seed(1)
    n = 256
    t = (torch.arange(n, **F64) - n / 2) * 2.0
    pulse = torch.complex(torch.exp(-(t / 20.0) ** 2), torch.zeros(n, **F64)) * 0.05**0.5
    noise = torch.complex(torch.randn(2, n, generator=g, **F64),
                          torch.randn(2, n, generator=g, **F64)) * 0.01
    x = pulse + noise[0]
    x2 = torch.stack([pulse, pulse * 0.5 + noise[1]])  # Two polarisations.
    arrays["ssfm_input"], arrays["ssfm_input_2pol"] = x.numpy(), x2.numpy()
    common = dict(length=40.0, sample_duration=2.0, **D)
    arrays["ssfm_fixed"] = SSFM(n_ssfm=20, **common)(x).numpy()
    arrays["ssfm_window"] = SSFM(n_ssfm=10, half_window_length=16, alpha=0.0,
                                 **common)(x).numpy()
    arrays["ssfm_manakov"] = SSFM(n_ssfm=8, with_manakov=True, gamma=2.0, **common)(x2).numpy()
    arrays["ssfm_adaptive"] = SSFM(n_ssfm="adaptive", phase_inc=5e-3, **common)(x).numpy()
    arrays["ssfm_linear"] = SSFM(n_ssfm=3, with_nonlinearity=False, **common)(x).numpy()
    arrays["edfa_unit_gain"] = EDFA(g=1.0, **D)(x).numpy()


def metrics(arrays):
    torch.manual_seed(2)
    array = PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                       polarization_type="V", antenna_pattern="omni", carrier_frequency=28e9,
                       **D)
    s = UMaScenario(28e9, "low", array, array, "downlink", **D)
    ut_loc = torch.tensor([[[80.0, 30.0, 1.5], [-150.0, 220.0, 1.5], [200.0, -60.0, 1.5]]],
                          **F64)
    bs_loc = torch.tensor([[[0.0, 0.0, 25.0], [350.0, 120.0, 25.0]]], **F64)
    s.set_topology(ut_loc=ut_loc, bs_loc=bs_loc, ut_orientations=torch.zeros(1, 3, 3, **F64),
                   bs_orientations=torch.zeros(1, 2, 3, **F64),
                   ut_velocities=torch.zeros(1, 3, 3, **F64),
                   in_state=torch.tensor([[False, False, True]]),
                   los=torch.tensor([[[True, False, False], [False, True, False]]]))
    lsp_gen, rays_gen = LSPGenerator(s), RaysGenerator(s)
    lsp_gen.topology_updated_callback()
    rays_gen.topology_updated_callback()
    lsp = lsp_gen()
    rays = rays_gen(lsp)
    for name in ("delays", "powers", "aoa", "aod", "zoa", "zod"):
        arrays[f"rays_{name}"] = getattr(rays, name).numpy()
    arrays["k_factor"] = lsp.k_factor.numpy()
    for name in ("los", "los_aoa", "los_aod", "los_zoa", "los_zod"):
        arrays[f"scenario_{name}"] = getattr(s, name).numpy()
    arrays["c_ds"] = s.get_param("cDS").numpy()
    serving = torch.tensor([[0, 1, 1]])
    for tag, kwargs in (("", {}), ("_serving", {"serving": serving}),
                        ("_bare", {"include_los_component": False})):
        arrays[f"ds{tag}"] = delay_spread_from_rays(
            rays, lsp, s, **kwargs, **({"include_subclusters": False} if tag == "_bare"
                                       else {})).numpy()
        for key, value in angular_spreads_from_rays(rays, lsp, s, **kwargs).items():
            arrays[f"{key}{tag}"] = value.numpy()

    g = torch.Generator().manual_seed(3)
    h = torch.complex(torch.randn(2, 4, 2, 9, generator=g, **F64),
                      torch.randn(2, 4, 2, 9, generator=g, **F64))
    tau = torch.rand(2, 9, generator=g, **F64) * 1e-6
    arrays["prb_h"], arrays["prb_tau"] = h.numpy(), tau.numpy()
    arrays["prb_sv"] = prb_singular_values(h, tau, 3.5e9, 30e3).numpy()
    arrays["prb_sv_index"] = prb_singular_values(h, tau, 3.5e9, 30e3, prb_index=5).numpy()


def main():
    sionna.phy.config.device = "cpu"
    arrays = {}
    discrete(arrays)
    optical(arrays)
    metrics(arrays)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "discrete_optical_metrics.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()

"""Test vectors for `HandheldUTArray` (TR 38.901 V19.2.0 Clause 7.3).

Writes `fixtures/phy/channel/tr38901/handheld.npz` in double precision on
CPU: the geometry and `element_field` of several configurations, and
`ChannelCoefficientsGenerator` outputs (NLoS and LoS) with a handheld array
at each end, on fixed rays.

    python tools/fixtures/phy/channel/tr38901/handheld.py
"""

import math
from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.channel.tr38901 import ChannelCoefficientsGenerator, HandheldUTArray, PanelArray
from sionna.phy.channel.tr38901.channel_coefficients import Rays, Topology

OUT = Path(__file__).parents[5] / "fixtures" / "phy" / "channel" / "tr38901"
VERSION = {"sionna_version": np.str_(sionna.__version__)}
FC = 7e9
# (name, constructor arguments)
CONFIGS = (
    ("single_v", dict(polarization="single")),
    ("single_h4", dict(polarization="single", polarization_type="H",
                       antenna_locations="tr38901-4")),
    ("dual_cross", dict(polarization="dual", antenna_locations=(2, 4, 6),
                        port_power_offsets_db=[0.0, 3.0, 1.5, 0.0, 6.0, 2.0])),
    ("dual_vh", dict(polarization="dual", polarization_type="VH", antenna_pattern="38.901",
                     device_depth=0.16, device_width=0.08)),
)


def main():
    sionna.phy.config.device = "cpu"
    g = torch.Generator().manual_seed(7)
    arrays = {}
    theta = (torch.rand(5, 7, generator=g, dtype=torch.float64) * math.pi)
    phi = (torch.rand(5, 7, generator=g, dtype=torch.float64) * 2 - 1) * math.pi
    arrays["theta"], arrays["phi"] = theta.numpy(), phi.numpy()
    for name, kwargs in CONFIGS:
        arr = HandheldUTArray(FC, **kwargs, precision="double", device="cpu")
        arrays[f"{name}_ant_pos"] = arr.ant_pos.numpy()
        arrays[f"{name}_port_basis"] = arr.port_basis.numpy()
        arrays[f"{name}_field"] = arr.element_field(theta, phi).numpy()

    # The generator with a handheld array at the UT (rx) and at the BS (tx).
    tx = HandheldUTArray(FC, polarization="single", polarization_type="H",
                         antenna_locations=(1, 5), precision="double", device="cpu")
    rx = HandheldUTArray(FC, polarization="dual", antenna_locations="tr38901-4",
                         port_power_offsets_db=[0, 1, 2, 3, 0, 1, 2, 3],
                         precision="double", device="cpu")
    gen = ChannelCoefficientsGenerator(FC, tx, rx, subclustering=False, precision="double",
                                       device="cpu")
    b, c, r = 2, 3, 20
    shape = (b, 1, 1, c, r)
    delays = torch.sort(torch.rand(b, 1, 1, c, generator=g, dtype=torch.float64), dim=-1).values
    delays = delays * 1e-6
    delays[..., 0] = 0.0
    powers = torch.rand(b, 1, 1, c, generator=g, dtype=torch.float64) + 0.1
    powers = powers / powers.sum(dim=-1, keepdim=True)
    angle = lambda lo, hi: torch.rand(shape, generator=g, dtype=torch.float64) * (hi - lo) + lo  # noqa: E731
    rays = dict(delays=delays, powers=powers, aoa=angle(-math.pi, math.pi),
                aod=angle(-math.pi, math.pi), zoa=angle(0.1, math.pi - 0.1),
                zod=angle(0.1, math.pi - 0.1), xpr=torch.full(shape, 8.0, dtype=torch.float64))
    phases = angle(-math.pi, math.pi).unsqueeze(-1).expand(*shape, 4).clone()
    phases = phases + torch.rand(*shape, 4, generator=g, dtype=torch.float64)
    topo = dict(velocities=torch.randn(b, 1, 3, generator=g, dtype=torch.float64) * 5.0,
                moving_end="rx",
                los_aoa=torch.tensor([[[0.4]], [[-0.7]]], dtype=torch.float64),
                los_aod=torch.tensor([[[-0.2]], [[0.9]]], dtype=torch.float64),
                los_zoa=torch.tensor([[[1.3]], [[1.7]]], dtype=torch.float64),
                los_zod=torch.tensor([[[1.6]], [[1.2]]], dtype=torch.float64),
                distance_3d=torch.tensor([[[40.0]], [[90.0]]], dtype=torch.float64),
                tx_orientations=torch.tensor([[[0.3, 0.1, -0.2]], [[-0.5, 0.2, 0.4]]],
                                             dtype=torch.float64),
                rx_orientations=torch.tensor([[[2.1, -0.3, 0.5]], [[1.0, 0.4, -0.6]]],
                                             dtype=torch.float64))
    k_factor = torch.tensor([[[4.0]], [[8.0]]], dtype=torch.float64)
    for key, value in {**rays, **topo}.items():
        if isinstance(value, torch.Tensor):
            arrays[f"cc_{key}"] = value.numpy()
    arrays["cc_phases"], arrays["cc_k_factor"] = phases.numpy(), k_factor.numpy()
    for tag, los in (("nlos", False), ("los", True)):
        ray_obj = Rays(**rays)
        ray_obj.phases = phases
        topology = Topology(**topo, los=torch.full((b, 1, 1), los))
        h, d = gen(num_time_samples=4, sampling_frequency=15e3, k_factor=k_factor, rays=ray_obj,
                   topology=topology)
        arrays[f"cc_{tag}_h"], arrays[f"cc_{tag}_d"] = h.numpy(), d.numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "handheld.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()

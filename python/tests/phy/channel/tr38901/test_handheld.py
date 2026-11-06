"""Tests for `HandheldUTArray` and its use by `ChannelCoefficientsGenerator`,
compared with Sionna 2.2.1 (`fixtures/phy/channel/tr38901/handheld.npz`)."""

import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.channel.tr38901 import ChannelCoefficientsGenerator, HandheldUTArray
from sionna_rs.phy.channel.tr38901.channel_coefficients import Rays, Topology

FC = 7e9
F64 = dict(dtype=torch.float64)
CONFIGS = (
    ("single_v", dict(polarization="single")),
    ("single_h4", dict(polarization="single", polarization_type="H",
                       antenna_locations="tr38901-4")),
    ("dual_cross", dict(polarization="dual", antenna_locations=(2, 4, 6),
                        port_power_offsets_db=[0.0, 3.0, 1.5, 0.0, 6.0, 2.0])),
    ("dual_vh", dict(polarization="dual", polarization_type="VH", antenna_pattern="38.901",
                     device_depth=0.16, device_width=0.08)),
)
DEVICES = ["cpu", pytest.param("cuda", marks=gpu)]


@pytest.fixture(scope="module")
def f():
    return load("phy/channel/tr38901/handheld.npz")


@pytest.mark.parametrize("name, kwargs", CONFIGS)
@pytest.mark.parametrize("device", DEVICES)
def test_geometry_and_fields_match_sionna(f, name, kwargs, device):
    arr = HandheldUTArray(FC, **kwargs, **F64, device=device)
    assert rel(arr.ant_pos, f[f"{name}_ant_pos"]) < 1e-15
    assert rel(arr.port_basis, f[f"{name}_port_basis"]) < 1e-15
    theta = torch.from_numpy(f["theta"]).to(device)
    phi = torch.from_numpy(f["phi"]).to(device)
    assert rel(arr.element_field(theta, phi), f[f"{name}_field"]) < 1e-13


@pytest.mark.parametrize("device", DEVICES)
def test_channel_coefficients_with_handheld_arrays_match_sionna(f, device):
    tx = HandheldUTArray(FC, polarization="single", polarization_type="H",
                         antenna_locations=(1, 5), **F64, device=device)
    rx = HandheldUTArray(FC, polarization="dual", antenna_locations="tr38901-4",
                         port_power_offsets_db=[0, 1, 2, 3, 0, 1, 2, 3], **F64, device=device)
    gen = ChannelCoefficientsGenerator(FC, tx, rx, subclustering=False, dtype=torch.complex128,
                                       device=device)
    t = lambda key: torch.from_numpy(f[f"cc_{key}"]).to(device)  # noqa: E731
    rays = Rays(delays=t("delays"), powers=t("powers"), aoa=t("aoa"), aod=t("aod"),
                zoa=t("zoa"), zod=t("zod"), xpr=t("xpr"), phases=t("phases"))
    for tag, los in (("nlos", False), ("los", True)):
        topo = Topology(velocities=t("velocities"), moving_end="rx", los_aoa=t("los_aoa"),
                        los_aod=t("los_aod"), los_zoa=t("los_zoa"), los_zod=t("los_zod"),
                        los=torch.full((2, 1, 1), los, device=device),
                        distance_3d=t("distance_3d"), tx_orientations=t("tx_orientations"),
                        rx_orientations=t("rx_orientations"))
        h, d = gen(num_time_samples=4, sampling_frequency=15e3, k_factor=t("k_factor"),
                   rays=rays, topology=topo)
        assert rel(h, f[f"cc_{tag}_h"]) < 1e-12, tag
        assert rel(d, f[f"cc_{tag}_d"]) < 1e-12, tag


def test_ports_look_outward_and_cross_polarizations_are_orthogonal():
    arr = HandheldUTArray(FC, polarization="dual", **F64)
    boresight = arr.port_basis[..., 0]  # local x-axis of each port
    assert torch.allclose(boresight, arr.ant_pos / arr.ant_pos.norm(dim=-1, keepdim=True))
    # Along its boresight, a port's two fields are unit and orthogonal.
    theta = torch.acos(boresight[:8, 2])
    phi = torch.atan2(boresight[:8, 1], boresight[:8, 0])
    field = arr.element_field(theta, phi)  # [16, 8, 2]
    pol1 = field[torch.arange(8), torch.arange(8)]
    pol2 = field[torch.arange(8, 16), torch.arange(8)]
    assert torch.allclose((pol1 * pol2).sum(-1), torch.zeros(8, **F64), atol=1e-12)
    gain = 10 ** (5.3 / 20)  # the handheld pattern's maximum gain
    assert torch.allclose(pol1.norm(dim=-1), torch.full((8,), gain, **F64))


def test_arguments_are_checked():
    with pytest.raises(ValueError, match="'single' or 'dual'"):
        HandheldUTArray(FC, polarization="triple")
    with pytest.raises(ValueError, match="'V' or 'H'"):
        HandheldUTArray(FC, polarization_type="cross")
    with pytest.raises(ValueError, match="1 to 8"):
        HandheldUTArray(FC, antenna_locations=(0, 3))
    with pytest.raises(ValueError, match="one value per antenna port"):
        HandheldUTArray(FC, antenna_locations=(1, 2), port_power_offsets_db=[0.0])
    with pytest.raises(RuntimeError, match="single polarization"):
        HandheldUTArray(FC).ant_pol2  # noqa: B018

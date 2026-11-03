"""Clustered delay line (CDL) channel model from 3GPP TR 38.901.

Follows `CDL` in Sionna 2.2.1's `sionna/phy/channel/tr38901/cdl.py` (kind a,
plain PyTorch). Supports profiles `"A"`–`"E"` (v19.2 and v16.1), arbitrary
`PanelArray`/`AntennaArray`/`Antenna` TX and RX arrays, uplink/downlink
directions, orientations, velocities, and LoS K-factor models (`"D"`, `"E"`).
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from sionna_rs.phy.channel.channel_model import ChannelModel
from sionna_rs.phy.channel.tr38901.channel_coefficients import (
    ChannelCoefficientsGenerator,
    Rays,
    Topology,
)
from sionna_rs.phy.channel.utils import deg_2_rad

__all__ = ["CDL"]

_DATA_DIR = Path(__file__).parent / "data"
_RAY_OFFSETS = (
    0.0447, -0.0447, 0.1413, -0.1413, 0.2492, -0.2492, 0.3715, -0.3715,
    0.5129, -0.5129, 0.6797, -0.6797, 0.8844, -0.8844, 1.1481, -1.1481,
    1.5195, -1.5195, 2.1551, -2.1551,
)


def _load_cdl_json(model: str, spec_version: str) -> dict:
    if spec_version not in ("16.1", "19.2"):
        raise ValueError(f"spec_version must be '16.1' or '19.2', got {spec_version!r}")
    subdir = "v19_2" if spec_version == "19.2" else "v16_1"
    path = _DATA_DIR / subdir / f"CDL-{model}.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class CDL(ChannelModel):
    """3GPP TR 38.901 Clustered Delay Line channel model (`"A"`–`"E"`).

    Generates `(a, tau)` with shapes:
    - `a`: `[batch_size, 1, num_rx_ant, 1, num_tx_ant, num_clusters, num_time_steps]` complex
    - `tau`: `[batch_size, 1, 1, num_clusters]` real [s]
    """

    def __init__(
        self,
        model: str,
        delay_spread: float,
        carrier_frequency: float,
        ut_array,
        bs_array,
        direction: str = "downlink",
        ut_orientation: Tensor | np.ndarray | list[float] | None = None,
        bs_orientation: Tensor | np.ndarray | list[float] | None = None,
        ut_velocity: Tensor | np.ndarray | list[float] | None = None,
        min_speed: float = 0.0,
        max_speed: float = 0.0,
        normalize_delays: bool = True,
        dtype: torch.dtype = torch.complex64,
        device: torch.device | str | None = None,
        spec_version: str = "19.2",
        generator: torch.Generator | None = None,
    ):
        super().__init__()
        if model not in ("A", "B", "C", "D", "E"):
            raise ValueError(f"Invalid CDL model: {model!r}")
        if direction not in ("uplink", "downlink"):
            raise ValueError(f"Invalid direction: {direction!r}")
        if ut_array is None or bs_array is None:
            raise ValueError("Both `ut_array` and `bs_array` must be provided")

        self._cdtype = dtype if dtype.is_complex else (
            torch.complex128 if dtype == torch.float64 else torch.complex64
        )
        self._rdtype = self._cdtype.to_real()
        self._model = model
        self._spec_version = spec_version
        self._direction = direction
        self._min_speed = float(min_speed)
        self._max_speed = float(max_speed)
        self._normalize_delays = bool(normalize_delays)
        self._generator = generator

        self.register_buffer("_delay_spread",
                             torch.tensor(float(delay_spread), dtype=self._rdtype, device=device),
                             persistent=False)
        self.register_buffer("_carrier_frequency",
                             torch.tensor(float(carrier_frequency), dtype=self._rdtype, device=device),
                             persistent=False)

        if direction == "downlink":
            self._tx_array, self._rx_array = bs_array, ut_array
        else:
            self._tx_array, self._rx_array = ut_array, bs_array

        ut_o = ([math.pi, 0.0, 0.0] if ut_orientation is None else ut_orientation)
        bs_o = ([0.0, 0.0, 0.0] if bs_orientation is None else bs_orientation)
        self.register_buffer("_ut_orientation",
                             torch.as_tensor(ut_o, dtype=self._rdtype, device=device),
                             persistent=False)
        self.register_buffer("_bs_orientation",
                             torch.as_tensor(bs_o, dtype=self._rdtype, device=device),
                             persistent=False)
        if ut_velocity is not None:
            self.register_buffer("_ut_velocity",
                                 torch.as_tensor(ut_velocity, dtype=self._rdtype, device=device),
                                 persistent=False)
        else:
            self.register_buffer("_ut_velocity", None, persistent=False)

        self._load_parameters(device)
        self._cir_gen = ChannelCoefficientsGenerator(
            carrier_frequency=carrier_frequency,
            tx_array=self._tx_array,
            rx_array=self._rx_array,
            subclustering=False,
            dtype=self._cdtype,
            device=device,
            generator=generator,
        )

    def _load_parameters(self, device) -> None:
        params = _load_cdl_json(self._model, self._spec_version)
        self._has_los = bool(params["los"])
        self._num_clusters = int(params["num_clusters"])
        self._rays_per_cluster = 20

        delays = torch.tensor(params["delays"], dtype=self._rdtype, device=device)
        powers = torch.tensor(np.power(10.0, np.asarray(params["powers"], dtype=np.float64) / 10.0),
                              dtype=self._rdtype, device=device)
        powers = powers / powers.sum()

        aod = torch.tensor(params["aod"], dtype=self._rdtype, device=device)
        aoa = torch.tensor(params["aoa"], dtype=self._rdtype, device=device)
        zod = torch.tensor(params["zod"], dtype=self._rdtype, device=device)
        zoa = torch.tensor(params["zoa"], dtype=self._rdtype, device=device)
        c_aod = float(params["cASD"])
        c_aoa = float(params["cASA"])
        c_zod = float(params["cZSD"])
        c_zoa = float(params["cZSA"])
        xpr = torch.tensor(10.0 ** (float(params["xpr"]) / 10.0), dtype=self._rdtype, device=device)

        if self._has_los:
            los_power = powers[0]
            powers = powers[1:]
            delays = delays[1:]
            los_aod, aod = aod[0], aod[1:]
            los_aoa, aoa = aoa[0], aoa[1:]
            los_zod, zod = zod[0], zod[1:]
            los_zoa, zoa = zoa[0], zoa[1:]
            norm_fact = powers.sum()
            powers = powers / norm_fact
            k_factor = los_power / norm_fact
            los_angles = (deg_2_rad(los_aod), deg_2_rad(los_aoa),
                          deg_2_rad(los_zod), deg_2_rad(los_zoa))
        else:
            k_factor = torch.tensor(0.0, dtype=self._rdtype, device=device)
            z = torch.tensor(0.0, dtype=self._rdtype, device=device)
            los_angles = (z, z, z, z)

        if self._normalize_delays:
            delays = delays * self._delay_spread

        basis = torch.tensor(_RAY_OFFSETS, dtype=self._rdtype, device=device).unsqueeze(0)
        aod = deg_2_rad(aod.unsqueeze(1) + c_aod * basis)
        aoa = deg_2_rad(aoa.unsqueeze(1) + c_aoa * basis)
        zod = deg_2_rad(zod.unsqueeze(1) + c_zod * basis)
        zoa = deg_2_rad(zoa.unsqueeze(1) + c_zoa * basis)

        los_aod_r, los_aoa_r, los_zod_r, los_zoa_r = los_angles
        if self._direction == "uplink":
            aod, aoa = aoa, aod
            zod, zoa = zoa, zod
            los_aod_r, los_aoa_r = los_aoa_r, los_aod_r
            los_zod_r, los_zoa_r = los_zoa_r, los_zod_r

        self.register_buffer("_delays", delays, persistent=False)
        self.register_buffer("_powers", powers, persistent=False)
        self.register_buffer("_k_factor", k_factor, persistent=False)
        self.register_buffer("_aod", aod, persistent=False)
        self.register_buffer("_aoa", aoa, persistent=False)
        self.register_buffer("_zod", zod, persistent=False)
        self.register_buffer("_zoa", zoa, persistent=False)
        self.register_buffer("_xpr", xpr, persistent=False)
        self.register_buffer("_los_aod", los_aod_r, persistent=False)
        self.register_buffer("_los_aoa", los_aoa_r, persistent=False)
        self.register_buffer("_los_zod", los_zod_r, persistent=False)
        self.register_buffer("_los_zoa", los_zoa_r, persistent=False)

    @property
    def spec_version(self) -> str:
        return self._spec_version

    @property
    def num_clusters(self) -> int:
        return self._num_clusters

    @property
    def has_los(self) -> bool:
        return self._has_los

    @property
    def delays(self) -> Tensor:
        return self._delays

    @property
    def powers(self) -> Tensor:
        return self._powers

    @property
    def k_factor(self) -> Tensor:
        return self._k_factor

    def _get_velocity(self, batch_size: int) -> Tensor:
        if self._ut_velocity is not None:
            v = self._ut_velocity
            return v.unsqueeze(0).expand(batch_size, -1) if v.dim() == 1 else v
        dev = self._delays.device
        v_r = (torch.rand((batch_size, 1), dtype=self._rdtype, device=dev,
                          generator=self._generator)
               * (self._max_speed - self._min_speed) + self._min_speed)
        v_phi = torch.rand((batch_size, 1), dtype=self._rdtype, device=dev,
                           generator=self._generator) * (2.0 * math.pi)
        v_theta = torch.rand((batch_size, 1), dtype=self._rdtype, device=dev,
                             generator=self._generator) * math.pi
        return torch.cat([
            v_r * torch.cos(v_phi) * torch.sin(v_theta),
            v_r * torch.sin(v_phi) * torch.sin(v_theta),
            v_r * torch.cos(v_theta),
        ], dim=-1)

    def _shuffle_angles(self, angles: Tensor) -> Tensor:
        r = torch.randn(angles.shape, dtype=self._rdtype, device=angles.device,
                        generator=self._generator)
        return torch.gather(angles, dim=-1, index=torch.argsort(r, dim=-1))

    def _create_topology(self, batch_size: int, velocity: Tensor) -> Topology:
        dev = self._delays.device
        los_aoa = self._los_aoa.reshape(1, 1, 1).expand(batch_size, 1, 1)
        los_aod = self._los_aod.reshape(1, 1, 1).expand(batch_size, 1, 1)
        los_zoa = self._los_zoa.reshape(1, 1, 1).expand(batch_size, 1, 1)
        los_zod = self._los_zod.reshape(1, 1, 1).expand(batch_size, 1, 1)
        los = torch.full((batch_size, 1, 1), self._has_los, dtype=torch.bool, device=dev)
        dist = torch.zeros((batch_size, 1, 1), dtype=self._rdtype, device=dev)

        ut_o = self._ut_orientation
        ut_o = (ut_o.unsqueeze(0).expand(batch_size, -1) if ut_o.dim() == 1 else ut_o).unsqueeze(1)
        bs_o = self._bs_orientation
        bs_o = (bs_o.unsqueeze(0).expand(batch_size, -1) if bs_o.dim() == 1 else bs_o).unsqueeze(1)
        if self._direction == "downlink":
            tx_o, rx_o, moving = bs_o, ut_o, "rx"
        else:
            tx_o, rx_o, moving = ut_o, bs_o, "tx"

        return Topology(
            velocities=velocity.unsqueeze(1), moving_end=moving,
            los_aoa=los_aoa, los_aod=los_aod, los_zoa=los_zoa, los_zod=los_zod,
            los=los, distance_3d=dist, tx_orientations=tx_o, rx_orientations=rx_o,
        )

    def _create_rays(self, batch_size: int) -> Rays:
        c, r = self._num_clusters, self._rays_per_cluster
        delays = self._delays.reshape(1, 1, 1, c).expand(batch_size, 1, 1, -1)
        powers = self._powers.reshape(1, 1, 1, c).expand(batch_size, 1, 1, -1)
        aod = self._shuffle_angles(self._aod.reshape(1, 1, 1, c, r).expand(batch_size, 1, 1, -1, -1))
        aoa = self._shuffle_angles(self._aoa.reshape(1, 1, 1, c, r).expand(batch_size, 1, 1, -1, -1))
        zod = self._shuffle_angles(self._zod.reshape(1, 1, 1, c, r).expand(batch_size, 1, 1, -1, -1))
        zoa = self._shuffle_angles(self._zoa.reshape(1, 1, 1, c, r).expand(batch_size, 1, 1, -1, -1))
        xpr = self._xpr.reshape(1, 1, 1, 1, 1).expand(batch_size, 1, 1, c, r)
        return Rays(delays=delays, powers=powers, aoa=aoa, aod=aod, zoa=zoa, zod=zod, xpr=xpr)

    def forward(self, batch_size: int, num_time_steps: int,
                sampling_frequency: float) -> tuple[Tensor, Tensor]:
        velocity = self._get_velocity(batch_size)
        topology = self._create_topology(batch_size, velocity)
        rays = self._create_rays(batch_size)
        k_factor = self._k_factor.reshape(1, 1, 1).expand(batch_size, 1, 1)
        h, delays = self._cir_gen(
            num_time_samples=num_time_steps,
            sampling_frequency=sampling_frequency,
            k_factor=k_factor,
            rays=rays,
            topology=topology,
        )
        return h.permute(0, 2, 4, 1, 5, 3, 6), delays.permute(0, 2, 1, 3)

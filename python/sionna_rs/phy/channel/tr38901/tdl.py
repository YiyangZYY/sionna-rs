"""Tapped delay line (TDL) channel model from 3GPP TR 38.901 / TS 38.101-4.

Follows `TDL` in Sionna 2.2.1's `sionna/phy/channel/tr38901/tdl.py` (kind a,
plain PyTorch). Supports scalable profiles `"A"`–`"E"` (v19.2 and v16.1),
fixed-delay TS 38.101-4 profiles `"A10"`, `"A30"`, `"B100"`, `"C60"`, `"C300"`,
`"D10"`, `"D30"`, and `"custom"` profiles.
"""

import json
import math
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from sionna_rs.phy.channel.channel_model import ChannelModel

__all__ = ["TDL"]

SPEED_OF_LIGHT = 299_792_458.0
_DATA_DIR = Path(__file__).parent / "data"

_TDL_PARAMETER_FILES: dict[str, tuple[str, float | None]] = {
    "A": ("TDL-A.json", None),
    "B": ("TDL-B.json", None),
    "C": ("TDL-C.json", None),
    "D": ("TDL-D.json", None),
    "E": ("TDL-E.json", None),
    "A10": ("TDL-A10.json", 10e-9),
    "A30": ("TDL-A30.json", 30e-9),
    "B100": ("TDL-B100.json", 100e-9),
    "C60": ("TDL-C60.json", 60e-9),
    "C300": ("TDL-C300.json", 300e-9),
    "D10": ("TDL-D10.json", 10e-9),
    "D30": ("TDL-D30.json", 30e-9),
}


def _load_tdl_json(fname: str, fixed_profile: bool, spec_version: str) -> dict:
    if fixed_profile:
        path = _DATA_DIR / "ts_38_101_4_v19_2_2" / fname
    else:
        if spec_version not in ("16.1", "19.2"):
            raise ValueError(f"spec_version must be '16.1' or '19.2', got {spec_version!r}")
        subdir = "v19_2" if spec_version == "19.2" else "v16_1"
        path = _DATA_DIR / subdir / fname
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


class TDL(ChannelModel):
    """3GPP TR 38.901 / TS 38.101-4 Tapped Delay Line channel model.

    Generates `(a, tau)` with shapes:
    - `a`: `[batch_size, 1, num_rx_ant, 1, num_tx_ant, num_clusters, num_time_steps]` complex
    - `tau`: `[batch_size, 1, 1, num_clusters]` real [s]

    Supports `"A"`–`"E"`, `"A10"`, `"A30"`, `"B100"`, `"C60"`, `"C300"`, `"D10"`,
    `"D30"`, and `"custom"` (with `delays` and `powers` in dB).
    """

    def __init__(
        self,
        model: str,
        delay_spread: float | None = None,
        carrier_frequency: float | None = None,
        num_sinusoids: int = 20,
        los_angle_of_arrival: float = math.acos(0.7),
        min_speed: float = 0.0,
        max_speed: float | None = None,
        num_rx_ant: int = 1,
        num_tx_ant: int = 1,
        spatial_corr_mat: Tensor | np.ndarray | None = None,
        rx_corr_mat: Tensor | np.ndarray | None = None,
        tx_corr_mat: Tensor | np.ndarray | None = None,
        dtype: torch.dtype = torch.complex64,
        device: torch.device | str | None = None,
        spec_version: str = "19.2",
        generator: torch.Generator | None = None,
        *,
        delays: Sequence[float] | np.ndarray | Tensor | None = None,
        powers: Sequence[float] | np.ndarray | Tensor | None = None,
        los: bool = False,
        scale_delays: bool = False,
    ):
        super().__init__()
        if carrier_frequency is None:
            raise TypeError("carrier_frequency is required")
        self._cdtype = dtype if dtype.is_complex else (
            torch.complex128 if dtype == torch.float64 else torch.complex64
        )
        self._rdtype = self._cdtype.to_real()
        self._device = device
        self._generator = generator
        self._spec_version = spec_version

        if model == "custom":
            if delays is None or powers is None:
                raise ValueError("`delays` and `powers` are required when model='custom'")
            self._los = bool(los)
            self._scale_delays = bool(scale_delays)
            if self._scale_delays and delay_spread is None:
                raise TypeError("delay_spread is required when scale_delays=True")
            delay_spread = 0.0 if delay_spread is None else float(delay_spread)
            raw_delays = np.asarray(delays, dtype=np.float64)
            raw_powers_db = np.asarray(powers, dtype=np.float64)
            if raw_delays.shape != raw_powers_db.shape or raw_delays.ndim != 1:
                raise ValueError("`delays` and `powers` must be 1D sequences of equal length")
            self._num_clusters = len(raw_delays) - (1 if self._los else 0)
            self._init_pdp(raw_delays, raw_powers_db, is_seconds=not self._scale_delays)
        else:
            if model not in _TDL_PARAMETER_FILES:
                raise ValueError(
                    f"model must be 'custom' or one of {list(_TDL_PARAMETER_FILES)}, got {model!r}"
                )
            fname, fixed_ds = _TDL_PARAMETER_FILES[model]
            if fixed_ds is None:
                if delay_spread is None:
                    raise TypeError(f"delay_spread is required for scalable model {model!r}")
            elif delay_spread is None:
                delay_spread = fixed_ds
            elif delay_spread != fixed_ds:
                warnings.warn(
                    f"Delay spread is fixed to {int(round(fixed_ds * 1e9))}ns for model {model!r}",
                    UserWarning, stacklevel=2,
                )
                delay_spread = fixed_ds
            params = _load_tdl_json(fname, fixed_profile=fixed_ds is not None,
                                    spec_version=spec_version)
            self._los = bool(params["los"])
            self._scale_delays = bool(params["scale_delays"])
            self._num_clusters = int(params["num_clusters"])
            self._init_pdp(
                np.asarray(params["delays"], dtype=np.float64),
                np.asarray(params["powers"], dtype=np.float64),
                is_seconds=False,
            )

        self._num_rx_ant = int(num_rx_ant)
        self._num_tx_ant = int(num_tx_ant)
        self._num_sinusoids = int(num_sinusoids)

        self.register_buffer("_carrier_frequency",
                             torch.tensor(float(carrier_frequency), dtype=self._rdtype, device=device),
                             persistent=False)
        self.register_buffer("_los_angle_of_arrival",
                             torch.tensor(float(los_angle_of_arrival), dtype=self._rdtype, device=device),
                             persistent=False)
        self.register_buffer("_delay_spread",
                             torch.tensor(float(delay_spread), dtype=self._rdtype, device=device),
                             persistent=False)
        self.register_buffer("_min_speed",
                             torch.tensor(float(min_speed), dtype=self._rdtype, device=device),
                             persistent=False)
        if max_speed is None:
            max_speed_t = self._min_speed.clone()
        else:
            if float(max_speed) < float(min_speed):
                raise ValueError("min_speed cannot be larger than max_speed")
            max_speed_t = torch.tensor(float(max_speed), dtype=self._rdtype, device=device)
        self.register_buffer("_max_speed", max_speed_t, persistent=False)

        self.register_buffer("_min_doppler", self._compute_doppler(self._min_speed), persistent=False)
        self.register_buffer("_max_doppler", self._compute_doppler(self._max_speed), persistent=False)

        alpha_const = (2.0 * math.pi / self._num_sinusoids) * torch.arange(
            1, self._num_sinusoids + 1, dtype=self._rdtype, device=device
        )
        self.register_buffer("_alpha_const", alpha_const.reshape(1, 1, 1, 1, 1, 1, 1, self._num_sinusoids),
                             persistent=False)

        self.register_buffer("_spatial_corr_mat_sqrt", None, persistent=False)
        self.register_buffer("_rx_corr_mat_sqrt", None, persistent=False)
        self.register_buffer("_tx_corr_mat_sqrt", None, persistent=False)
        if spatial_corr_mat is not None:
            mat = torch.as_tensor(spatial_corr_mat, dtype=self._cdtype, device=device)
            self.register_buffer("_spatial_corr_mat_sqrt", torch.linalg.cholesky(mat), persistent=False)
        else:
            if rx_corr_mat is not None:
                mat = torch.as_tensor(rx_corr_mat, dtype=self._cdtype, device=device)
                self.register_buffer("_rx_corr_mat_sqrt", torch.linalg.cholesky(mat), persistent=False)
            if tx_corr_mat is not None:
                mat = torch.as_tensor(tx_corr_mat, dtype=self._cdtype, device=device)
                self.register_buffer("_tx_corr_mat_sqrt", torch.linalg.cholesky(mat), persistent=False)

    def _init_pdp(self, delays_arr: np.ndarray, powers_db: np.ndarray, is_seconds: bool) -> None:
        self._delays_in_seconds = is_seconds
        mean_powers = np.power(10.0, powers_db / 10.0)
        if self._los:
            los_power = mean_powers[0]
            mean_powers = mean_powers[1:]
            delays_arr = delays_arr[1:]
            norm = float(np.sum(mean_powers) + los_power)
            los_power = los_power / norm
            mean_powers = mean_powers / norm
        else:
            los_power = 0.0
            mean_powers = mean_powers / float(np.sum(mean_powers))

        self.register_buffer("_delays",
                             torch.tensor(delays_arr, dtype=self._rdtype, device=self._device),
                             persistent=False)
        self.register_buffer("_mean_powers",
                             torch.tensor(mean_powers, dtype=self._rdtype, device=self._device),
                             persistent=False)
        self.register_buffer("_los_power",
                             torch.tensor(float(los_power), dtype=self._rdtype, device=self._device),
                             persistent=False)

    def _compute_doppler(self, speed: Tensor) -> Tensor:
        return (2.0 * math.pi / SPEED_OF_LIGHT) * speed * self._carrier_frequency

    @property
    def num_clusters(self) -> int:
        return self._num_clusters

    @property
    def spec_version(self) -> str:
        return self._spec_version

    @property
    def los(self) -> bool:
        return self._los

    @property
    def k_factor(self) -> Tensor:
        if not self._los:
            raise RuntimeError("This property is only available for LoS models")
        return self._los_power / self._mean_powers[0]

    @property
    def delays(self) -> Tensor:
        if self._scale_delays:
            return self._delays * self._delay_spread
        if self._delays_in_seconds:
            return self._delays
        return self._delays * 1e-9

    @property
    def mean_powers(self) -> Tensor:
        if self._los:
            return torch.cat([self._mean_powers[:1] + self._los_power, self._mean_powers[1:]], dim=0)
        return self._mean_powers

    @property
    def mean_power_los(self) -> Tensor:
        if not self._los:
            raise RuntimeError("This property is only available for LoS models")
        return self._los_power

    @property
    def delay_spread(self) -> Tensor:
        return self._delay_spread

    @delay_spread.setter
    def delay_spread(self, value: float) -> None:
        if self._scale_delays:
            self.register_buffer(
                "_delay_spread",
                torch.tensor(float(value), dtype=self._rdtype, device=self._delay_spread.device),
                persistent=False,
            )
        else:
            warnings.warn("The delay spread cannot be set with this model", UserWarning, stacklevel=2)

    def forward(self, batch_size: int, num_time_steps: int,
                sampling_frequency: float) -> tuple[Tensor, Tensor]:
        dev = self._delays.device
        sample_times = (
            torch.arange(num_time_steps, dtype=self._rdtype, device=dev) / float(sampling_frequency)
        ).reshape(1, 1, 1, 1, 1, 1, num_time_steps, 1)

        doppler = torch.rand(
            (batch_size, 1, 1, 1, 1, 1, 1, 1), dtype=self._rdtype, device=dev,
            generator=self._generator,
        ) * (self._max_doppler - self._min_doppler) + self._min_doppler

        theta = torch.rand(
            (batch_size, 1, 1, 1, 1, self._num_clusters, 1, self._num_sinusoids),
            dtype=self._rdtype, device=dev, generator=self._generator,
        ) * (2.0 * math.pi / self._num_sinusoids) - (math.pi / self._num_sinusoids)
        alpha = self._alpha_const + theta

        phi = torch.rand(
            (batch_size, 1, self._num_rx_ant, 1, self._num_tx_ant,
             self._num_clusters, 1, self._num_sinusoids),
            dtype=self._rdtype, device=dev, generator=self._generator,
        ) * (2.0 * math.pi) - math.pi

        argument = doppler * sample_times * torch.cos(alpha) + phi
        h = torch.complex(torch.cos(argument), torch.sin(argument)).sum(dim=-1)
        h = h * (1.0 / math.sqrt(self._num_sinusoids))

        mean_powers = self._mean_powers.reshape(1, 1, 1, 1, 1, self._num_clusters, 1)
        h = h * torch.sqrt(mean_powers)

        if self._los:
            phi_0 = torch.rand(
                (batch_size, 1, 1, 1, 1, 1, 1), dtype=self._rdtype, device=dev,
                generator=self._generator,
            ) * (2.0 * math.pi) - math.pi
            arg_spec = (
                doppler.squeeze(-1) * sample_times.squeeze(-1)
                * torch.cos(self._los_angle_of_arrival) + phi_0
            )
            h_spec = torch.complex(torch.cos(arg_spec), torch.sin(arg_spec)) * torch.sqrt(self._los_power)
            h = torch.cat([h[:, :, :, :, :, :1, :] + h_spec, h[:, :, :, :, :, 1:, :]], dim=5)

        tau = self.delays.reshape(1, 1, 1, self._num_clusters).expand(batch_size, 1, 1, -1)

        if self._spatial_corr_mat_sqrt is not None:
            # [B, 1, 1, P, T, RxA, TxA] -> flatten last 2 -> matmul -> unflatten
            h = h.permute(0, 1, 3, 5, 6, 2, 4).reshape(
                batch_size, 1, 1, self._num_clusters, num_time_steps,
                self._num_rx_ant * self._num_tx_ant, 1,
            )
            h = torch.matmul(self._spatial_corr_mat_sqrt, h).squeeze(-1)
            h = h.reshape(
                batch_size, 1, 1, self._num_clusters, num_time_steps,
                self._num_rx_ant, self._num_tx_ant,
            ).permute(0, 1, 5, 2, 6, 3, 4)
        elif self._rx_corr_mat_sqrt is not None or self._tx_corr_mat_sqrt is not None:
            h = h.permute(0, 1, 3, 5, 6, 2, 4)
            if self._rx_corr_mat_sqrt is not None:
                h = torch.matmul(self._rx_corr_mat_sqrt, h)
            if self._tx_corr_mat_sqrt is not None:
                h = torch.matmul(h, self._tx_corr_mat_sqrt.mH)
            h = h.permute(0, 1, 5, 2, 6, 3, 4)

        return h.detach(), tau.detach()

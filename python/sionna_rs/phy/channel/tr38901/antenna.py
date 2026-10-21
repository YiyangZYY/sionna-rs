"""3GPP TR 38.901 antenna elements, panels, and panel arrays.

Follows `AntennaElement`, `AntennaPanel`, `PanelArray`, `Antenna`, and
`AntennaArray` in Sionna 2.2.1's `sionna/phy/channel/tr38901/antenna.py`
(kind a, plain PyTorch). Plotting (`show`) and `HandheldUTArray` are not
ported yet.
"""

import math

import numpy as np
import torch
from torch import Tensor, nn

__all__ = [
    "AntennaElement",
    "AntennaPanel",
    "PanelArray",
    "Antenna",
    "AntennaArray",
]

SPEED_OF_LIGHT = 299_792_458.0
_ANTENNA_PATTERNS = ("omni", "38.901", "38.901-handheld")


def _radiation_pattern_38901_table(
    theta: Tensor,
    phi: Tensor,
    theta_3db_deg: float,
    phi_3db_deg: float,
    sla_v_db: float,
    a_max_db: float,
    g_e_max_db: float,
) -> Tensor:
    """Radiation power pattern from TR 38.901 Tables 7.3-1 / 7.3-2."""
    theta_3db = theta_3db_deg * (math.pi / 180.0)
    phi_3db = phi_3db_deg * (math.pi / 180.0)
    sla_v = torch.as_tensor(sla_v_db, dtype=theta.dtype, device=theta.device)
    a_max = torch.as_tensor(a_max_db, dtype=theta.dtype, device=theta.device)
    a_v = -torch.minimum(12.0 * ((theta - math.pi / 2.0) / theta_3db) ** 2, sla_v)
    a_h = -torch.minimum(12.0 * (phi / phi_3db) ** 2, a_max)
    a_db = -torch.minimum(-(a_v + a_h), a_max) + g_e_max_db
    return torch.pow(10.0, a_db / 10.0)


class AntennaElement(nn.Module):
    """3GPP TR 38.901 antenna element (`"omni"`, `"38.901"`, or `"38.901-handheld"`).

    :param pattern: radiation pattern name.
    :param slant_angle: polarization slant angle [rad].
    :param dtype: real float dtype (`torch.float32` or `torch.float64`).
    :param device: device for buffers.
    """

    def __init__(self, pattern: str, slant_angle: float = 0.0,
                 dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None):
        super().__init__()
        if pattern not in _ANTENNA_PATTERNS:
            raise ValueError(f"pattern must be one of {list(_ANTENNA_PATTERNS)}, got {pattern!r}")
        self._pattern = pattern
        self._dtype = dtype.to_real() if dtype.is_complex else dtype
        self.register_buffer("_slant_angle",
                             torch.tensor(float(slant_angle), dtype=self._dtype, device=device),
                             persistent=False)

    @property
    def pattern(self) -> str:
        return self._pattern

    @property
    def slant_angle(self) -> Tensor:
        return self._slant_angle

    def _radiation_pattern(self, theta: Tensor, phi: Tensor) -> Tensor:
        if self._pattern == "omni":
            return torch.ones_like(theta)
        if self._pattern == "38.901":
            return _radiation_pattern_38901_table(theta, phi, 65.0, 65.0, 30.0, 30.0, 8.0)
        return _radiation_pattern_38901_table(theta, phi, 125.0, 125.0, 22.5, 22.5, 5.3)

    def field(self, theta: Tensor, phi: Tensor) -> tuple[Tensor, Tensor]:
        """Vertical and horizontal field pattern `(F_theta, F_phi)` (TR 38.901 7.3-4/5)."""
        dev = self._slant_angle.device
        theta = theta.to(dtype=self._dtype, device=dev)
        phi = phi.to(dtype=self._dtype, device=dev)
        a = torch.sqrt(self._radiation_pattern(theta, phi))
        return a * torch.cos(self._slant_angle), a * torch.sin(self._slant_angle)


class AntennaPanel(nn.Module):
    """Single 3GPP TR 38.901 antenna panel in the local y-z plane, centered at origin."""

    def __init__(self, num_rows: int, num_cols: int, polarization: str,
                 vertical_spacing: float, horizontal_spacing: float,
                 dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None):
        super().__init__()
        if polarization not in ("single", "dual"):
            raise ValueError("polarization must be either 'single' or 'dual'")
        rdtype = dtype.to_real() if dtype.is_complex else dtype
        self._num_rows = int(num_rows)
        self._num_cols = int(num_cols)
        self._polarization = polarization
        self.register_buffer("_vertical_spacing",
                             torch.tensor(float(vertical_spacing), dtype=rdtype, device=device),
                             persistent=False)
        self.register_buffer("_horizontal_spacing",
                             torch.tensor(float(horizontal_spacing), dtype=rdtype, device=device),
                             persistent=False)

        p = 1 if polarization == "single" else 2
        ant_pos = np.zeros((self._num_rows * self._num_cols * p, 3), dtype=np.float64)
        for i in range(self._num_rows):
            for j in range(self._num_cols):
                ant_pos[i + j * self._num_rows] = [
                    0.0,
                    j * float(horizontal_spacing),
                    -i * float(vertical_spacing),
                ]
        offset = np.array([
            0.0,
            -(self._num_cols - 1) * float(horizontal_spacing) / 2.0,
            (self._num_rows - 1) * float(vertical_spacing) / 2.0,
        ])
        ant_pos += offset
        if polarization == "dual":
            n_single = self._num_rows * self._num_cols
            ant_pos[n_single:] = ant_pos[:n_single]
        self.register_buffer("_ant_pos", torch.tensor(ant_pos, dtype=rdtype, device=device),
                             persistent=False)

    @property
    def ant_pos(self) -> Tensor:
        return self._ant_pos

    @property
    def num_rows(self) -> int:
        return self._num_rows

    @property
    def num_cols(self) -> int:
        return self._num_cols

    @property
    def polarization(self) -> str:
        return self._polarization

    @property
    def vertical_spacing(self) -> Tensor:
        return self._vertical_spacing

    @property
    def horizontal_spacing(self) -> Tensor:
        return self._horizontal_spacing


class PanelArray(nn.Module):
    """3GPP TR 38.901 multi-panel antenna array in the local y-z plane.

    All element positions `ant_pos` are stored in meters (scaled by wavelength
    `c / carrier_frequency`).
    """

    def __init__(
        self,
        num_rows_per_panel: int,
        num_cols_per_panel: int,
        polarization: str,
        polarization_type: str,
        antenna_pattern: str,
        carrier_frequency: float,
        num_rows: int = 1,
        num_cols: int = 1,
        panel_vertical_spacing: float | None = None,
        panel_horizontal_spacing: float | None = None,
        element_vertical_spacing: float | None = None,
        element_horizontal_spacing: float | None = None,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        if polarization not in ("single", "dual"):
            raise ValueError("polarization must be either 'single' or 'dual'")
        rdtype = dtype.to_real() if dtype.is_complex else dtype

        d_v = 0.5 if element_vertical_spacing is None else float(element_vertical_spacing)
        d_h = 0.5 if element_horizontal_spacing is None else float(element_horizontal_spacing)
        p_v = ((num_rows_per_panel - 1) * d_v + 0.5
               if panel_vertical_spacing is None else float(panel_vertical_spacing))
        p_h = ((num_cols_per_panel - 1) * d_h + 0.5
               if panel_horizontal_spacing is None else float(panel_horizontal_spacing))

        if not (p_h > (num_cols_per_panel - 1) * d_h):
            raise ValueError("Panel horizontal spacing must be larger than the panel width")
        if not (p_v > (num_rows_per_panel - 1) * d_v):
            raise ValueError("Panel vertical spacing must be larger than panel height")

        self._num_rows = int(num_rows)
        self._num_cols = int(num_cols)
        self._num_rows_per_panel = int(num_rows_per_panel)
        self._num_cols_per_panel = int(num_cols_per_panel)
        self._polarization = polarization
        self._polarization_type = polarization_type
        self._num_panels = self._num_rows * self._num_cols
        p = 1 if polarization == "single" else 2
        self._num_panel_ant = self._num_rows_per_panel * self._num_cols_per_panel * p
        self._num_ant = self._num_panels * self._num_panel_ant

        lambda_0 = SPEED_OF_LIGHT / float(carrier_frequency)
        self.register_buffer("_lambda_0", torch.tensor(lambda_0, dtype=rdtype, device=device),
                             persistent=False)
        self.register_buffer("_panel_vertical_spacing", torch.tensor(p_v, dtype=rdtype, device=device),
                             persistent=False)
        self.register_buffer("_panel_horizontal_spacing", torch.tensor(p_h, dtype=rdtype, device=device),
                             persistent=False)
        self.register_buffer("_element_vertical_spacing", torch.tensor(d_v, dtype=rdtype, device=device),
                             persistent=False)
        self.register_buffer("_element_horizontal_spacing", torch.tensor(d_h, dtype=rdtype, device=device),
                             persistent=False)

        if polarization == "single":
            if polarization_type not in ("V", "H"):
                raise ValueError("For single polarization, polarization_type must be 'V' or 'H'")
            slant = 0.0 if polarization_type == "V" else math.pi / 2.0
            self._ant_pol1 = AntennaElement(antenna_pattern, slant, dtype=rdtype, device=device)
            self._ant_pol2: AntennaElement | None = None
        else:
            if polarization_type not in ("VH", "cross"):
                raise ValueError("For dual polarization, polarization_type must be 'VH' or 'cross'")
            slant = 0.0 if polarization_type == "VH" else -math.pi / 4.0
            self._ant_pol1 = AntennaElement(antenna_pattern, slant, dtype=rdtype, device=device)
            self._ant_pol2 = AntennaElement(antenna_pattern, slant + math.pi / 2.0,
                                            dtype=rdtype, device=device)

        panel = AntennaPanel(self._num_rows_per_panel, self._num_cols_per_panel,
                             polarization, d_v, d_h, dtype=torch.float64, device="cpu")
        pos = panel.ant_pos.numpy()
        ant_pos = np.zeros((self._num_ant, 3), dtype=np.float64)
        count = 0
        for j in range(self._num_cols):
            for i in range(self._num_rows):
                ant_pos[count * self._num_panel_ant:(count + 1) * self._num_panel_ant] = (
                    pos + np.array([0.0, j * p_h, -i * p_v])
                )
                count += 1
        ant_pos += np.array([
            0.0,
            -(self._num_cols - 1) * p_h / 2.0,
            (self._num_rows - 1) * p_v / 2.0,
        ])
        ant_pos *= lambda_0
        self.register_buffer("_ant_pos", torch.tensor(ant_pos, dtype=rdtype, device=device),
                             persistent=False)

        ind = np.arange(self._num_ant).reshape(self._num_panels * p, -1)
        ind_pol1 = torch.tensor(ind[::p].reshape(-1), dtype=torch.int64, device=device)
        self.register_buffer("_ant_ind_pol1", ind_pol1, persistent=False)
        if polarization == "single":
            ind_pol2 = torch.empty(0, dtype=torch.int64, device=device)
            pos_pol2 = torch.empty(0, dtype=rdtype, device=device)
        else:
            ind_pol2 = torch.tensor(ind[1::2].reshape(-1), dtype=torch.int64, device=device)
            pos_pol2 = self._ant_pos[ind_pol2]
        self.register_buffer("_ant_ind_pol2", ind_pol2, persistent=False)
        self.register_buffer("_ant_pos_pol1", self._ant_pos[ind_pol1], persistent=False)
        self.register_buffer("_ant_pos_pol2", pos_pol2, persistent=False)

    @property
    def num_rows(self) -> int:
        return self._num_rows

    @property
    def num_cols(self) -> int:
        return self._num_cols

    @property
    def num_rows_per_panel(self) -> int:
        return self._num_rows_per_panel

    @property
    def num_cols_per_panel(self) -> int:
        return self._num_cols_per_panel

    @property
    def polarization(self) -> str:
        return self._polarization

    @property
    def polarization_type(self) -> str:
        return self._polarization_type

    @property
    def panel_vertical_spacing(self) -> Tensor:
        return self._panel_vertical_spacing

    @property
    def panel_horizontal_spacing(self) -> Tensor:
        return self._panel_horizontal_spacing

    @property
    def element_vertical_spacing(self) -> Tensor:
        return self._element_vertical_spacing

    @property
    def element_horizontal_spacing(self) -> Tensor:
        return self._element_horizontal_spacing

    @property
    def num_panels(self) -> int:
        return self._num_panels

    @property
    def num_panels_ant(self) -> int:
        return self._num_panel_ant

    @property
    def num_ant(self) -> int:
        return self._num_ant

    @property
    def ant_pol1(self) -> AntennaElement:
        return self._ant_pol1

    @property
    def ant_pol2(self) -> AntennaElement:
        if self._polarization != "dual":
            raise RuntimeError("This property is not defined with single polarization")
        assert self._ant_pol2 is not None
        return self._ant_pol2

    @property
    def ant_pos(self) -> Tensor:
        return self._ant_pos

    @property
    def ant_ind_pol1(self) -> Tensor:
        return self._ant_ind_pol1

    @property
    def ant_ind_pol2(self) -> Tensor:
        if self._polarization != "dual":
            raise RuntimeError("This property is not defined with single polarization")
        return self._ant_ind_pol2

    @property
    def ant_pos_pol1(self) -> Tensor:
        return self._ant_pos_pol1

    @property
    def ant_pos_pol2(self) -> Tensor:
        if self._polarization != "dual":
            raise RuntimeError("This property is not defined with single polarization")
        return self._ant_pos_pol2


class Antenna(PanelArray):
    """Single 3GPP TR 38.901 antenna (`1 x 1` `PanelArray`)."""

    def __init__(self, polarization: str, polarization_type: str,
                 antenna_pattern: str, carrier_frequency: float,
                 dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None):
        super().__init__(
            num_rows_per_panel=1, num_cols_per_panel=1,
            polarization=polarization, polarization_type=polarization_type,
            antenna_pattern=antenna_pattern, carrier_frequency=carrier_frequency,
            dtype=dtype, device=device,
        )


class AntennaArray(PanelArray):
    """Single-panel `num_rows x num_cols` 3GPP TR 38.901 antenna array."""

    def __init__(self, num_rows: int, num_cols: int, polarization: str,
                 polarization_type: str, antenna_pattern: str,
                 carrier_frequency: float,
                 vertical_spacing: float | None = None,
                 horizontal_spacing: float | None = None,
                 dtype: torch.dtype = torch.float32,
                 device: torch.device | str | None = None):
        super().__init__(
            num_rows_per_panel=num_rows, num_cols_per_panel=num_cols,
            polarization=polarization, polarization_type=polarization_type,
            antenna_pattern=antenna_pattern, carrier_frequency=carrier_frequency,
            element_vertical_spacing=vertical_spacing,
            element_horizontal_spacing=horizontal_spacing,
            dtype=dtype, device=device,
        )

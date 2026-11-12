"""3GPP TR 38.901 antenna elements, panels, and panel arrays.

Follows `AntennaElement`, `AntennaPanel`, `PanelArray`, `Antenna`, and
`AntennaArray` in Sionna 2.2.1's `sionna/phy/channel/tr38901/antenna.py`
(kind a, plain PyTorch), and `HandheldUTArray` (TR 38.901 V19.2.0 Clause
7.3, Figures 7.3-2 and 7.3-3). Plotting (`show`) is not ported.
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
    "HandheldUTArray",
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
    a_v = -torch.clamp(12.0 * ((theta - math.pi / 2.0) / theta_3db) ** 2, max=sla_v_db)
    a_h = -torch.clamp(12.0 * (phi / phi_3db) ** 2, max=a_max_db)
    a_db = -torch.clamp(-(a_v + a_h), max=a_max_db) + g_e_max_db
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

    def show(self) -> list:
        """Plot vertical cut, horizontal cut, and 3D radiation power pattern."""
        import matplotlib.pyplot as plt

        dev = self._slant_angle.device
        theta = torch.linspace(0.0, math.pi, 361, dtype=self._dtype, device=dev)
        phi = torch.linspace(-math.pi, math.pi, 361, dtype=self._dtype, device=dev)
        a_v = (10.0 * torch.log10(self._radiation_pattern(theta, torch.zeros_like(theta)))).cpu().numpy()
        a_h = (10.0 * torch.log10(self._radiation_pattern(
            torch.full_like(phi, math.pi / 2.0), phi))).cpu().numpy()

        fig_v = plt.figure()
        ax_v = fig_v.add_subplot(111, projection="polar")
        ax_v.plot(theta.cpu().numpy(), a_v)
        ax_v.set_theta_zero_location("N")
        ax_v.set_theta_direction(-1)
        ax_v.set_title(r"Vertical cut of the radiation pattern ($\phi = 0$)")
        ax_v.legend([self._pattern])

        fig_h = plt.figure()
        ax_h = fig_h.add_subplot(111, projection="polar")
        ax_h.plot(phi.cpu().numpy(), a_h)
        ax_h.set_theta_zero_location("E")
        ax_h.set_title(r"Horizontal cut of the radiation pattern ($\theta = \pi/2$)")
        ax_h.legend([self._pattern])

        th3 = torch.linspace(0.0, math.pi, 50, dtype=self._dtype, device=dev)
        ph3 = torch.linspace(-math.pi, math.pi, 50, dtype=self._dtype, device=dev)
        ph_g, th_g = torch.meshgrid(ph3, th3, indexing="xy")
        a = self._radiation_pattern(th_g, ph_g)
        fig_3d = plt.figure()
        ax_3d = fig_3d.add_subplot(111, projection="3d")
        ax_3d.plot_surface((a * torch.sin(th_g) * torch.cos(ph_g)).cpu().numpy(),
                           (a * torch.sin(th_g) * torch.sin(ph_g)).cpu().numpy(),
                           (a * torch.cos(th_g)).cpu().numpy(),
                           rstride=1, cstride=1, linewidth=0, antialiased=False, alpha=0.5)
        ax_3d.view_init(elev=30.0, azim=-45.0)
        ax_3d.set_xlabel("x")
        ax_3d.set_ylabel("y")
        ax_3d.set_zlabel("z")
        ax_3d.set_title(f"Radiation power pattern ({self._pattern})")
        return [fig_v, fig_h, fig_3d]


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

    def show(self):
        """Plot the antenna element positions of this panel in the y-z plane."""
        import matplotlib.pyplot as plt

        pos = self._ant_pos.detach().cpu().numpy()
        fig, ax = plt.subplots()
        ax.scatter(pos[:, 1], pos[:, 2], marker="o")
        ax.set_xlabel("y (m)")
        ax.set_ylabel("z (m)")
        ax.set_title("Antenna Panel")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True)
        return fig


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

    def show(self):
        """Plot the antenna element positions of the array in the y-z plane."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        pos1 = self._ant_pos_pol1.detach().cpu().numpy()
        ax.scatter(pos1[:, 1], pos1[:, 2], marker="o", label="Polarization 1")
        if self._polarization == "dual":
            pos2 = self._ant_pos_pol2.detach().cpu().numpy()
            ax.scatter(pos2[:, 1], pos2[:, 2], marker="x", label="Polarization 2")
        ax.set_xlabel("y (m)")
        ax.set_ylabel("z (m)")
        ax.set_title("Antenna Array")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True)
        ax.legend()
        return fig

    def show_element_radiation_pattern(self) -> list:
        """Plot the radiation pattern of the array's reference antenna element."""
        return self._ant_pol1.show()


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


def _spherical_unit_vector(theta: Tensor, phi: Tensor) -> Tensor:
    """The unit vector of direction `(theta, phi)`, `[..., 3]`."""
    return torch.stack([torch.sin(theta) * torch.cos(phi), torch.sin(theta) * torch.sin(phi),
                        torch.cos(theta)], dim=-1)


def _spherical_basis(theta: Tensor, phi: Tensor) -> tuple[Tensor, Tensor]:
    """The unit vectors `theta_hat` and `phi_hat` at `(theta, phi)`, `[..., 3]` each."""
    e_theta = torch.stack([torch.cos(theta) * torch.cos(phi), torch.cos(theta) * torch.sin(phi),
                           -torch.sin(theta)], dim=-1)
    e_phi = torch.stack([-torch.sin(phi), torch.cos(phi), torch.zeros_like(phi)], dim=-1)
    return e_theta, e_phi


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if norm == 0:
        raise ValueError("Candidate antenna position must not be the origin")
    return v / norm


def _rotate(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """`v` rotated by `angle` about `axis` (Rodrigues)."""
    axis = _unit(axis)
    return (v * np.cos(angle) + np.cross(axis, v) * np.sin(angle)
            + axis * np.dot(axis, v) * (1.0 - np.cos(angle)))


def _port_basis(boresight: np.ndarray, polarization: np.ndarray) -> np.ndarray:
    """The local axes of a port as columns `[x, y, z]`: x along the boresight,
    z against the polarization direction (so the field is along theta_hat)."""
    x = _unit(boresight)
    z = -_unit(polarization)
    y = _unit(np.cross(z, x))
    z = _unit(np.cross(x, y))
    return np.stack([x, y, z], axis=-1)


class HandheldUTArray(nn.Module):
    """The handheld UT array of TR 38.901 V19.2.0 Clause 7.3.

    Ports sit at candidate locations 1 to 8 on the edge of a flat device in
    the local x-y plane (Figure 7.3-2), `device_depth` along x and
    `device_width` along y. Each port looks radially outward, so every port
    has its own boresight; the local z-axis is the device normal from which
    the polarizations are derived (Figure 7.3-3). The single polarization is
    `boresight x z`; `"H"` takes the direction orthogonal to it, and `"cross"`
    rotates it by 45 degrees about the boresight (the second port uses the
    phi field component).

    It has the interface of `PanelArray`, plus `element_field`, the per-port
    field vectors that `ChannelCoefficientsGenerator` uses in place of the
    shared element pattern.

    :param antenna_locations: `"tr38901"` (all eight), `"tr38901-4"`
        (1, 7, 3, 5), or a sequence of candidate indices.
    :param port_power_offsets_db: a power loss [dB] per port, as the
        standard allows for hand or body blockage; default none.
    """

    _CANDIDATE_FRACTIONS = {1: (-0.5, -0.5), 2: (0.0, -0.5), 3: (0.5, -0.5), 4: (0.5, 0.0),
                            5: (0.5, 0.5), 6: (0.0, 0.5), 7: (-0.5, 0.5), 8: (-0.5, 0.0)}

    def __init__(self, carrier_frequency: float, polarization: str = "single",
                 polarization_type: str | None = None, antenna_locations="tr38901",
                 antenna_pattern: str = "38.901-handheld", device_depth: float = 0.15,
                 device_width: float = 0.07, port_power_offsets_db=None,
                 dtype: torch.dtype = torch.float32, device: torch.device | str | None = None):
        super().__init__()
        if polarization not in ("single", "dual"):
            raise ValueError("polarization must be either 'single' or 'dual'")
        if polarization_type is None:
            polarization_type = "V" if polarization == "single" else "cross"
        if polarization == "single" and polarization_type not in ("V", "H"):
            raise ValueError("For single polarization, polarization_type must be 'V' or 'H'")
        if polarization == "dual" and polarization_type not in ("VH", "cross"):
            raise ValueError("For dual polarization, polarization_type must be 'VH' or 'cross'")
        rdtype = dtype.to_real() if dtype.is_complex else dtype
        self._dtype = rdtype
        self._polarization, self._polarization_type = polarization, polarization_type
        self._antenna_pattern = antenna_pattern

        indices = self._parse_locations(antenna_locations)
        self._antenna_locations = indices
        positions = np.array([[fx * device_depth, fy * device_width, 0.0]
                              for fx, fy in (self._CANDIDATE_FRACTIONS[i] for i in indices)])
        normal = np.array([0.0, 0.0, 1.0])
        basis = []
        for pos in positions:
            boresight = _unit(pos)
            v_pol = _unit(np.cross(boresight, normal))
            if polarization == "single":
                pol = v_pol if polarization_type == "V" else _unit(np.cross(boresight, v_pol))
            else:
                pol = _rotate(v_pol, boresight, math.pi / 4) if polarization_type == "cross" else v_pol
            basis.append(_port_basis(boresight, pol))
        num_loc = len(indices)
        if polarization == "dual":  # the second port of a location: same axes, phi component
            positions_all = np.concatenate([positions, positions])
            basis = basis + basis
            components = [0] * num_loc + [1] * num_loc
        else:
            positions_all, components = positions, [0] * num_loc
        self._num_ant = len(components)

        if port_power_offsets_db is None:
            offsets = torch.zeros(self._num_ant, dtype=rdtype, device=device)
        else:
            offsets = torch.as_tensor(port_power_offsets_db, dtype=rdtype, device=device)
        if tuple(offsets.shape) != (self._num_ant,):
            raise ValueError("port_power_offsets_db must have one value per antenna port")

        buf = lambda name, x, dt=rdtype: self.register_buffer(  # noqa: E731
            name, torch.as_tensor(np.asarray(x), dtype=dt, device=device), persistent=False)
        buf("_lambda_0", 299792458.0 / carrier_frequency)
        buf("_device_size", [device_depth, device_width])
        buf("_candidate_pos", positions)
        buf("_ant_pos", positions_all)
        buf("_port_basis", np.stack(basis))  # [num_ant, 3, 3]
        buf("_port_field_component", components, torch.int64)
        self.register_buffer("_port_power_offsets_db", offsets, persistent=False)
        pol1 = np.arange(num_loc if polarization == "dual" else self._num_ant)
        pol2 = np.arange(num_loc, 2 * num_loc) if polarization == "dual" else np.zeros(0)
        buf("_ant_ind_pol1", pol1, torch.int64)
        buf("_ant_ind_pol2", pol2, torch.int64)
        self._ant_pol1 = AntennaElement(antenna_pattern, 0.0, dtype=rdtype, device=device)
        self._ant_pol2 = (AntennaElement(antenna_pattern, math.pi / 2, dtype=rdtype, device=device)
                          if polarization == "dual" else None)

    @classmethod
    def _parse_locations(cls, antenna_locations) -> tuple[int, ...]:
        if isinstance(antenna_locations, str):
            if antenna_locations == "tr38901":
                return tuple(range(1, 9))
            if antenna_locations == "tr38901-4":
                return (1, 7, 3, 5)
            raise ValueError("antenna_locations must be 'tr38901', 'tr38901-4', or a sequence "
                             "of candidate indices")
        indices = tuple(int(i) for i in antenna_locations)
        if not indices:
            raise ValueError("At least one antenna candidate location is required")
        if any(i not in cls._CANDIDATE_FRACTIONS for i in indices):
            raise ValueError("Handheld UT candidate locations must be integers from 1 to 8")
        return indices

    antenna_locations = property(lambda self: self._antenna_locations)
    antenna_pattern = property(lambda self: self._antenna_pattern)
    device_size = property(lambda self: self._device_size)
    candidate_pos = property(lambda self: self._candidate_pos)
    port_basis = property(lambda self: self._port_basis)
    port_field_component = property(lambda self: self._port_field_component)
    port_power_offsets_db = property(lambda self: self._port_power_offsets_db)
    polarization = property(lambda self: self._polarization)
    polarization_type = property(lambda self: self._polarization_type)
    num_panels = property(lambda self: 1)
    num_panels_ant = property(lambda self: self._num_ant)
    num_ant = property(lambda self: self._num_ant)
    ant_pol1 = property(lambda self: self._ant_pol1)
    ant_pos = property(lambda self: self._ant_pos)
    ant_ind_pol1 = property(lambda self: self._ant_ind_pol1)
    ant_pos_pol1 = property(lambda self: self._ant_pos[self._ant_ind_pol1])

    def _dual_only(self, value):
        if self._polarization != "dual":
            raise RuntimeError("This property is not defined with single polarization")
        return value

    ant_pol2 = property(lambda self: self._dual_only(self._ant_pol2))
    ant_ind_pol2 = property(lambda self: self._dual_only(self._ant_ind_pol2))
    ant_pos_pol2 = property(lambda self: self._dual_only(self._ant_pos[self._ant_ind_pol2]))

    def element_field(self, theta: Tensor, phi: Tensor) -> Tensor:
        """The field `(F_theta, F_phi)` of every port in the device's frame,
        `[num_ant, *theta.shape, 2]`, at zenith `theta` and azimuth `phi` [rad].

        A direction is taken into each port's local frame; there the port
        radiates the element pattern along theta_hat (component 0) or phi_hat
        (component 1); that field is brought back and projected on the
        device's theta_hat and phi_hat, then scaled by the port's power offset.
        """
        dev = self._port_basis.device
        theta = theta.to(dtype=self._dtype, device=dev)
        phi = phi.to(dtype=self._dtype, device=dev)
        rho = _spherical_unit_vector(theta, phi)
        rho_local = torch.einsum("aij,...i->a...j", self._port_basis, rho)
        theta_local = torch.acos(rho_local[..., 2].clamp(-1.0, 1.0))
        phi_local = torch.atan2(rho_local[..., 1], rho_local[..., 0])
        amplitude = torch.sqrt(self._ant_pol1._radiation_pattern(theta_local, phi_local))
        e_theta_local, e_phi_local = _spherical_basis(theta_local, phi_local)
        component = self._port_field_component.reshape([-1] + [1] * theta.dim() + [1])
        field_local = torch.where(component == 0, e_theta_local, e_phi_local)
        field_local = field_local * amplitude.unsqueeze(-1)
        field = torch.einsum("aij,a...j->a...i", self._port_basis, field_local)
        e_theta, e_phi = _spherical_basis(theta, phi)
        f_theta = (field * e_theta.unsqueeze(0)).sum(dim=-1)
        f_phi = (field * e_phi.unsqueeze(0)).sum(dim=-1)
        loss = (10 ** (-self._port_power_offsets_db / 20)).reshape([-1] + [1] * theta.dim())
        return torch.stack([f_theta * loss, f_phi * loss], dim=-1)

    def show(self):
        """Plot the handheld device outline and selected antenna port positions."""
        import matplotlib.pyplot as plt

        pos = self._ant_pos.detach().cpu().numpy()
        fig, ax = plt.subplots()
        ax.scatter(pos[:, 1], pos[:, 0], marker="o", edgecolor="red", facecolor="none", s=60,
                   label="Selected ports")
        ax.set_aspect("equal", adjustable="box")
        ax.invert_yaxis()
        ax.set_xlabel("y (m)")
        ax.set_ylabel("x (m)")
        ax.set_title("Handheld UT Array")
        ax.grid(True)
        ax.legend()
        return fig

    def show_element_radiation_pattern(self) -> list:
        """Plot the radiation pattern of the reference handheld antenna element."""
        return self._ant_pol1.show()

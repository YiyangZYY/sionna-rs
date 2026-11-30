"""Spiral hexagonal cell grid with wraparound and 3GPP hex-grid topology drops.

Follows `HexGrid` and `gen_hexgrid_topology` in Sionna 2.2.1's
`sionna/sys/topology.py` (kind a, plain PyTorch).
"""

import math

import torch
from torch import Tensor, nn

from sionna_rs._ops.sys import topology as _topo_ops
from sionna_rs.phy.channel.utils import random_ut_properties, set_3gpp_scenario_parameters
from sionna_rs.sys.topology.hexagon import Device, Hexagon, convert_hex_coord

__all__ = [
    "HexGrid",
    "gen_hexgrid_topology",
]


class HexGrid(nn.Module):
    """Spiral hexagonal grid of cells with wraparound mirror grids and uniform UT drops.

    :param num_rings: Number of concentric spiral rings (`>= 1`).
    :param cell_radius: Cell radius (center to corner) [m]. Provide exactly one
        of ``cell_radius`` or ``isd``.
    :param cell_height: BS height [m]. Defaults to `0.0`.
    :param isd: Inter-site distance [m]. Provide exactly one of ``cell_radius``
        or ``isd``.
    :param center_loc: Grid center coordinates `[2]` in ``center_loc_type``.
    :param center_loc_type: One of ``"offset"``, ``"axial"`` or ``"euclid"``.
    :param dtype: Floating-point dtype for geometry and UT drops.
    :param device: Target device.
    :param generator: Optional `torch.Generator` for reproducible UT drops.
    """

    def __init__(
        self,
        num_rings: int,
        cell_radius: float | None = None,
        cell_height: float = 0.0,
        isd: float | None = None,
        center_loc: list | tuple | Tensor = (0, 0),
        center_loc_type: str = "offset",
        dtype: torch.dtype = torch.float32,
        device: Device = None,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if (cell_radius is None) == (isd is None):
            raise ValueError("Exactly one of {'cell_radius', 'isd'} must be provided as input")

        self.dtype = dtype
        self.device = device
        self.generator = generator

        self._grid: dict[int, Hexagon] = {}
        self._num_rings: int | None = None
        self._cell_radius: Tensor | None = None
        self._isd: Tensor | None = None
        self._cell_height: Tensor | None = None
        self._mirror_cell_loc: Tensor | None = None
        self._mirror_displacements_offset: Tensor | None = None
        self._mirror_displacements_euclid: Tensor | None = None
        self._center_loc_type = center_loc_type
        self._center_loc: Tensor | None = None

        self.center_loc = center_loc
        self.cell_height = cell_height
        if cell_radius is not None:
            self.cell_radius = cell_radius
        if isd is not None:
            self.isd = isd
        self.num_rings = num_rings

    # ------------------------------------------------------------------ properties

    @property
    def grid(self) -> dict[int, Hexagon]:
        """Mapping from cell index `0..num_cells-1` to `Hexagon`."""
        return self._grid

    @property
    def cell_loc(self) -> Tensor:
        """Euclidean `(x, y, z)` coordinates `[num_cells, 3]` of cell centers [m]."""
        assert self._cell_height is not None
        xy = torch.stack([cell.coord_euclid for cell in self._grid.values()], dim=0)
        z = self._cell_height.reshape(1, 1).expand(xy.shape[0], 1)
        return torch.cat([xy, z], dim=-1)

    @property
    def center_loc(self) -> Tensor:
        """Grid center coordinates `[2]` in `center_loc_type`."""
        assert self._center_loc is not None
        return self._center_loc

    @center_loc.setter
    def center_loc(self, value: list | tuple | Tensor) -> None:
        loc_dtype = self.dtype if self._center_loc_type == "euclid" else torch.int32
        if isinstance(value, Tensor):
            self._center_loc = value.to(dtype=loc_dtype, device=self.device)
        else:
            self._center_loc = torch.tensor(value, dtype=loc_dtype, device=self.device)
        if self._num_rings is not None and self._cell_radius is not None:
            self._compute_grid()
            self._get_mirror_cell_loc()

    @property
    def num_rings(self) -> int:
        """Number of concentric rings in the spiral grid."""
        assert self._num_rings is not None
        return self._num_rings

    @num_rings.setter
    def num_rings(self, value: int) -> None:
        if not (value > 0):
            raise ValueError("The number of rings must be positive")
        self._num_rings = value
        if self._cell_radius is not None:
            self._compute_grid()
            self._get_mirror_displacements()
            self._get_mirror_cell_loc()

    @property
    def num_cells(self) -> int:
        """Total number of cells in the grid."""
        return len(self._grid)

    @property
    def cell_radius(self) -> Tensor:
        """Cell radius (center to corner) [m]."""
        assert self._cell_radius is not None
        return self._cell_radius

    @cell_radius.setter
    def cell_radius(self, value: float) -> None:
        if not (value > 0):
            raise ValueError("The cell radius must be positive")
        self._cell_radius = torch.tensor(value, dtype=self.dtype, device=self.device)
        self._isd = self._cell_radius * math.sqrt(3.0)
        for cell in self._grid.values():
            cell.radius = float(self._cell_radius.item())
        if self._num_rings is not None:
            self._get_mirror_displacements()
            self._get_mirror_cell_loc()

    @property
    def isd(self) -> Tensor:
        """Inter-site Euclidean distance [m]."""
        assert self._isd is not None
        return self._isd

    @isd.setter
    def isd(self, value: float) -> None:
        if not (value > 0):
            raise ValueError("The inter-site distance must be positive")
        self._isd = torch.tensor(value, dtype=self.dtype, device=self.device)
        self._cell_radius = self._isd / math.sqrt(3.0)
        for cell in self._grid.values():
            cell.radius = float(self._cell_radius.item())
        if self._num_rings is not None:
            self._get_mirror_displacements()
            self._get_mirror_cell_loc()

    @property
    def cell_height(self) -> Tensor:
        """Cell (BS) height [m]."""
        assert self._cell_height is not None
        return self._cell_height

    @cell_height.setter
    def cell_height(self, value: float) -> None:
        if not (value >= 0):
            raise ValueError("The cell height must be non-negative")
        self._cell_height = torch.tensor(value, dtype=self.dtype, device=self.device)
        if self._mirror_displacements_euclid is not None:
            self._get_mirror_cell_loc()

    @property
    def mirror_cell_loc(self) -> Tensor:
        """Base + 6 mirror cell coordinates `[num_cells, 7, 3]` [m]."""
        assert self._mirror_cell_loc is not None
        return self._mirror_cell_loc

    # ------------------------------------------------------------------ grid & mirrors

    def _compute_grid(self) -> None:
        assert self._cell_radius is not None and self._center_loc is not None and self._num_rings is not None
        self._grid = {}
        radius = float(self._cell_radius.item())
        self._grid[0] = Hexagon(
            radius,
            coord=self._center_loc.tolist(),
            coord_type=self._center_loc_type,
            dtype=self.dtype,
            device=self.device,
        )
        center_q = int(self._grid[0].coord_axial[0].item())
        center_r = int(self._grid[0].coord_axial[1].item())

        hex_key = 1
        for ring_radius in range(1, self._num_rings + 1):
            hex_curr = Hexagon(
                radius,
                coord=(-ring_radius + center_q, ring_radius + center_r),
                coord_type="axial",
                dtype=self.dtype,
                device=self.device,
            )
            for direction_idx in range(6):
                for _ in range(ring_radius):
                    self._grid[hex_key] = hex_curr
                    hex_curr = hex_curr.neighbor(axial_direction_idx=direction_idx)
                    hex_key += 1

    def _get_mirror_displacements(self) -> None:
        assert self._num_rings is not None and self._cell_radius is not None
        nr = self._num_rings
        self._mirror_displacements_offset = torch.tensor(
            [
                [0, 0],
                [2 * nr + 1, 0],
                [nr, int(3 * nr / 2 + 1 - 0.5 * (nr & 1))],
                [-nr - 1, int(3 * nr / 2 + 0.5 * (nr & 1))],
                [-(2 * nr + 1), -1],
                [-nr, -int(3 * nr / 2 + 0.5 * (nr & 1) + 1)],
                [nr + 1, -int(3 * nr / 2 + 1 - 0.5 * (nr & 1))],
            ],
            dtype=torch.int32,
            device=self.device,
        )
        self._mirror_displacements_euclid = convert_hex_coord(
            self._mirror_displacements_offset,
            "offset2euclid",
            hex_radius=self._cell_radius,
            dtype=self.dtype,
            device=self.device,
        )

    def _get_mirror_cell_loc(self) -> None:
        assert self._mirror_displacements_euclid is not None
        disp_3d = torch.cat(
            [
                self._mirror_displacements_euclid,
                torch.zeros(7, 1, dtype=self.dtype, device=self.device),
            ],
            dim=-1,
        )
        self._mirror_cell_loc = self.cell_loc.unsqueeze(1) + disp_3d.unsqueeze(0)

    # ------------------------------------------------------------------ UT drop & wraparound

    def _as_scalar(self, value: float | Tensor) -> Tensor:
        if isinstance(value, Tensor):
            return value.detach().clone().to(dtype=self.dtype, device=self.device)
        return torch.tensor(value, dtype=self.dtype, device=self.device)

    def forward(
        self,
        batch_size: int,
        num_ut_per_sector: int,
        min_bs_ut_dist: float | Tensor,
        max_bs_ut_dist: float | Tensor | None = None,
        min_ut_height: float | Tensor = 0.0,
        max_ut_height: float | Tensor = 0.0,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Drop UTs uniformly in each sector and compute wraparound distances.

        :return:
            - ``ut_loc``: `[batch_size, num_cells, 3, num_ut_per_sector, 3]` [m]
            - ``mirror_cell_per_ut_loc``: `[batch_size, num_cells, 3, num_ut_per_sector, num_cells, 3]` [m]
            - ``wraparound_dist``: `[batch_size, num_cells, 3, num_ut_per_sector, num_cells]` [m]
        """
        assert self._cell_radius is not None and self._isd is not None and self._cell_height is not None
        assert self._mirror_cell_loc is not None

        min_h = self._as_scalar(min_ut_height)
        max_h = self._as_scalar(max_ut_height)
        if not bool((max_h >= min_h).all()):
            raise ValueError("max_ut_height must be >= min_ut_height")

        min_d = self._as_scalar(min_bs_ut_dist)
        max_d = self._cell_radius if max_bs_ut_dist is None else self._as_scalar(max_bs_ut_dist)
        if not bool((min_d <= max_d).all()):
            raise ValueError("min_bs_ut_dist must not exceed max_bs_ut_dist")

        cell_h = self._cell_height
        within_range = (max_h >= cell_h) & (cell_h >= min_h)
        min_dist_z = torch.where(
            within_range,
            torch.zeros((), dtype=self.dtype, device=self.device),
            torch.minimum(torch.abs(cell_h - min_h), torch.abs(cell_h - max_h)),
        )
        max_dist_z = torch.maximum(torch.abs(cell_h - min_h), torch.abs(cell_h - max_h))

        min_d = torch.maximum(min_d, min_dist_z)
        r_min2 = min_d**2 - min_dist_z**2
        r_max2 = max_d**2 - max_dist_z**2

        if not bool((torch.sqrt(r_min2) <= self._isd / 2.0).all()):
            raise ValueError("The minimum BS-UT distance cannot be larger than half the inter-site distance")

        gen = self.generator if generator is None else generator
        shape = (batch_size, self.num_cells, 3, num_ut_per_sector)

        # Angle within half a sector, [-pi/6, pi/6].
        alpha_half = torch.rand(shape, dtype=self.dtype, device=self.device, generator=gen) * (
            math.pi / 3.0
        ) - (math.pi / 6.0)
        r_max = torch.minimum(self._isd / (2.0 * torch.cos(alpha_half)), torch.sqrt(r_max2))

        # Uniform in squared radius for uniform area density.
        distance2 = (
            torch.rand(shape, dtype=self.dtype, device=self.device, generator=gen) * (r_max**2 - r_min2)
            + r_min2
        )
        distance = torch.sqrt(distance2)

        # Randomly assign to either half of the 120-degree sector, then shift by sector.
        side = (torch.rand(shape, dtype=self.dtype, device=self.device, generator=gen) < 0.5).to(self.dtype)
        alpha = alpha_half + (2.0 * side + 1.0) * (math.pi / 6.0)
        alpha_offset = torch.tensor(
            [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0], dtype=self.dtype, device=self.device
        ).reshape(1, 1, 3, 1)
        alpha = alpha + alpha_offset

        cell_loc_bcast = self.cell_loc.reshape(1, self.num_cells, 1, 1, 3)
        ut_xy = torch.stack([distance * torch.cos(alpha), distance * torch.sin(alpha)], dim=-1)
        ut_xy = ut_xy + cell_loc_bcast[..., :2]

        ut_z = (
            torch.rand((*shape, 1), dtype=self.dtype, device=self.device, generator=gen) * (max_h - min_h)
            + min_h
        )
        ut_loc = torch.cat([ut_xy, ut_z], dim=-1)

        # Wraparound: closest among base cell + 6 mirror images for each (UT, cell).
        if (
            self._mirror_displacements_euclid is not None
            and _topo_ops.runs(ut_xy, self.cell_loc[:, :2], self._mirror_displacements_euclid)
        ):
            dist_2d, closest_xy = _topo_ops.hex_wraparound(
                ut_xy, self.cell_loc[:, :2], self._mirror_displacements_euclid
            )
            dz = ut_z.unsqueeze(-1) - cell_h  # [B, C, 3, U, 1, 1] -> [B, C, 3, U, 1]
            wraparound_dist = torch.hypot(dist_2d, dz.squeeze(-1))
            cell_z = torch.full_like(closest_xy[..., :1], cell_h)
            mirror_cell_per_ut_loc = torch.cat([closest_xy, cell_z], dim=-1)
            return ut_loc, mirror_cell_per_ut_loc, wraparound_dist

        ut_bcast = ut_loc.unsqueeze(4).unsqueeze(5)  # [B, C, 3, U, 1, 1, 3]
        mirror_bcast = self._mirror_cell_loc.reshape(1, 1, 1, 1, self.num_cells, 7, 3)
        ut_mirror_dist = torch.norm(ut_bcast - mirror_bcast, p=2, dim=-1)  # [B, C, 3, U, C, 7]
        wraparound_dist, wraparound_mirror_idx = ut_mirror_dist.min(dim=-1)  # [B, C, 3, U, C]

        cell_indices = torch.arange(self.num_cells, device=ut_loc.device)
        mirror_cell_per_ut_loc = self._mirror_cell_loc[cell_indices, wraparound_mirror_idx]
        return ut_loc, mirror_cell_per_ut_loc, wraparound_dist

    # ------------------------------------------------------------------ visualization

    def show(
        self,
        show_mirrors: bool = False,
        show_coord: bool = False,
        show_coord_type: str = "euclid",
        show_sectors: bool = False,
        coord_fontsize: int = 8,
        fig=None,
        color: str = "b",
        label: str | None = "base",
    ):
        """Visualize the base hexagonal grid and optionally its 6 mirror grids."""
        import matplotlib.pyplot as plt

        if fig is None:
            fig, ax = plt.subplots()
        else:
            ax = fig.gca()

        if show_mirrors:
            assert self._cell_radius is not None and self._mirror_displacements_offset is not None
            base_offset = self._grid[0].coord_offset
            for rr in range(6):
                grid_mirror = HexGrid(
                    cell_radius=float(self._cell_radius.item()),
                    num_rings=self.num_rings,
                    center_loc=(base_offset + self._mirror_displacements_offset[rr + 1]).tolist(),
                    center_loc_type="offset",
                    dtype=self.dtype,
                    device=self.device,
                )
                fig = grid_mirror.show(
                    color="r",
                    fig=fig,
                    show_mirrors=False,
                    show_coord=show_coord,
                    show_coord_type=show_coord_type,
                    label="mirror" if rr == 0 else None,
                )

        for cell_idx, cell in self._grid.items():
            corners = cell.corners().detach().cpu().numpy()
            ax.plot(
                [corners[-1][0], *[c[0] for c in corners]],
                [corners[-1][1], *[c[1] for c in corners]],
                color=color,
            )

            center = cell.coord_euclid.detach().cpu().numpy()
            if show_sectors:
                for sector, ii in enumerate((0, 2, 4)):
                    ax.plot(
                        [center[0], corners[ii][0]],
                        [center[1], corners[ii][1]],
                        linestyle="--",
                        color=color,
                    )
                    ax.annotate(
                        str(sector + 1),
                        xy=((center[0] + corners[ii + 1][0]) / 2, (center[1] + corners[ii + 1][1]) / 2),
                        horizontalalignment="center",
                        verticalalignment="center",
                    )

            if show_coord:
                coord_val = cell.coord_dict()[show_coord_type].detach().cpu().numpy()
                if show_coord_type == "euclid":
                    text = f"({coord_val[0]:.1f},{coord_val[1]:.1f})"
                else:
                    text = f"({coord_val[0]},{coord_val[1]})"
                ax.annotate(
                    text,
                    xy=(center[0], center[1]),
                    horizontalalignment="center",
                    verticalalignment="center",
                    fontsize=coord_fontsize,
                )
            else:
                ax.plot(
                    *center,
                    marker=".",
                    color=color,
                    label=(label + " cell") if (label is not None) and (cell_idx == 0) else None,
                )

        ax.set_aspect("equal", adjustable="box")
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
        fig.tight_layout()
        return fig


def gen_hexgrid_topology(
    batch_size: int,
    num_rings: int,
    num_ut_per_sector: int,
    scenario: str,
    min_bs_ut_dist: float | None = None,
    max_bs_ut_dist: float | None = None,
    isd: float | None = None,
    bs_height: float | None = None,
    min_ut_height: float | None = None,
    max_ut_height: float | None = None,
    indoor_probability: float | None = None,
    min_ut_velocity: float | None = None,
    max_ut_velocity: float | None = None,
    downtilt_to_sector_center: bool = True,
    los: bool | None = None,
    return_grid: bool = False,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
    generator: torch.Generator | None = None,
):
    """Generate UMi/UMa/RMa hexagonal-grid topologies (3GPP TR 38.901 Tables 7.2-1, 7.2-3).

    Returns ``(ut_loc, bs_loc, ut_orientations, bs_orientations, ut_velocities,
    in_state, los, bs_virtual_loc)``, plus ``grid`` if ``return_grid=True``.
    """
    (
        d_min,
        isd_t,
        bs_h,
        ut_h_min,
        ut_h_max,
        p_in,
        v_min,
        v_max,
    ) = set_3gpp_scenario_parameters(
        scenario,
        min_bs_ut_dist,
        isd,
        bs_height,
        min_ut_height,
        max_ut_height,
        indoor_probability,
        min_ut_velocity,
        max_ut_velocity,
        dtype=dtype,
        device=device,
    )

    max_d = (
        None
        if max_bs_ut_dist is None
        else (
            max_bs_ut_dist.to(dtype=dtype, device=device)
            if isinstance(max_bs_ut_dist, Tensor)
            else torch.tensor(max_bs_ut_dist, dtype=dtype, device=device)
        )
    )

    grid = HexGrid(
        isd=float(isd_t.item()),
        cell_height=float(bs_h.item()),
        num_rings=num_rings,
        dtype=dtype,
        device=device,
        generator=generator,
    )
    num_cells = grid.num_cells

    # BS positions: 3 co-located sectors per cell -> [batch_size, num_cells*3, 3]
    bs_loc = grid.cell_loc.repeat_interleave(3, dim=0).unsqueeze(0).expand(batch_size, -1, -1)

    # BS orientations: sector yaws [pi/3, pi, 5*pi/3], optional mechanical downtilt
    bs_yaw = (
        torch.tensor([math.pi / 3.0, math.pi, 5.0 * math.pi / 3.0], dtype=dtype, device=device)
        .repeat(num_cells)
        .reshape(1, num_cells * 3, 1)
        .expand(batch_size, -1, -1)
    )
    if downtilt_to_sector_center:
        sector_center = (d_min + 0.5 * isd_t) * 0.5
        bs_downtilt = 0.5 * math.pi - torch.atan(sector_center / bs_h)
    else:
        bs_downtilt = torch.tensor(0.0, dtype=dtype, device=device)
    bs_pitch = torch.full((batch_size, num_cells * 3, 1), float(bs_downtilt.item()), dtype=dtype, device=device)
    bs_roll = torch.zeros(batch_size, num_cells * 3, 1, dtype=dtype, device=device)
    bs_orientations = torch.cat([bs_yaw, bs_pitch, bs_roll], dim=-1)

    # UT drop and wraparound virtual BS locations
    ut_loc, bs_virtual_loc, _ = grid(
        batch_size,
        num_ut_per_sector,
        float(d_min.item()),
        max_bs_ut_dist=float(max_d.item()) if max_d is not None else None,
        min_ut_height=float(ut_h_min.item()),
        max_ut_height=float(ut_h_max.item()),
        generator=generator,
    )
    ut_loc = ut_loc.flatten(start_dim=1, end_dim=3)  # [batch_size, num_ut, 3]
    num_ut = ut_loc.shape[1]

    bs_virtual_loc = bs_virtual_loc.flatten(start_dim=1, end_dim=3)  # [B, num_ut, num_cells, 3]
    bs_virtual_loc = bs_virtual_loc.repeat_interleave(3, dim=2).permute(0, 2, 1, 3)  # [B, num_cells*3, num_ut, 3]

    ut_orientations, ut_velocities, in_state = random_ut_properties(
        batch_size,
        num_ut,
        p_in,
        v_min,
        v_max,
        dtype=dtype,
        device=device,
        generator=generator,
    )

    result = (
        ut_loc,
        bs_loc,
        ut_orientations,
        bs_orientations,
        ut_velocities,
        in_state,
        los,
        bs_virtual_loc,
    )
    if return_grid:
        return (*result, grid)
    return result

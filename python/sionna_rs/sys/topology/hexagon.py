"""Hexagonal grid coordinates and single-hexagon geometry.

Follows `get_num_hex_in_grid`, `convert_hex_coord` and `Hexagon` in Sionna
2.2.1's `sionna/sys/topology.py` (kind a, plain PyTorch).

Coordinates of hexagon centers in a flat-top hexagonal grid can be expressed in
three forms:
- ``"offset"``: integer ``(col, row)`` with odd columns shifted up by half a
  vertical inter-center step;
- ``"axial"``: integer ``(q, r)`` in the basis
  ``b1 = (3/2 r, sqrt(3)/2 r)``, ``b2 = (0, sqrt(3) r)``;
- ``"euclid"``: floating-point ``(x, y)`` in meters.
"""

import math

import torch
from torch import Tensor

__all__ = [
    "get_num_hex_in_grid",
    "convert_hex_coord",
    "Hexagon",
]

Device = torch.device | str | None

_VALID_CONVERSIONS = (
    "offset2euclid",
    "euclid2offset",
    "euclid2axial",
    "offset2axial",
    "axial2offset",
    "axial2euclid",
)

_NEIGHBOR_AXIAL_DIRECTIONS = (
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
)


def get_num_hex_in_grid(num_rings: int) -> int:
    """Number of hexagons in a spiral hexagonal grid with `num_rings` rings.

    Equals `1 + 3 * num_rings * (num_rings + 1)`.
    """
    return 1 + 3 * num_rings * (num_rings + 1)


def convert_hex_coord(
    coord: Tensor | list | tuple,
    conversion_type: str,
    hex_radius: float | Tensor | None = None,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
) -> Tensor:
    """Convert hexagon center coordinates `[..., 2]` between offset, axial and Euclidean.

    :param coord: Hexagon center coordinates of shape `[..., 2]`.
    :param conversion_type: One of ``"offset2euclid"``, ``"euclid2offset"``,
        ``"euclid2axial"``, ``"offset2axial"``, ``"axial2offset"``,
        ``"axial2euclid"``.
    :param hex_radius: Hexagon radius (center to corner) `[...]`, required for
        any conversion involving ``"euclid"``.
    :param dtype: Floating-point dtype for Euclidean coordinates.
    :param device: Target device.
    """
    if conversion_type not in _VALID_CONVERSIONS:
        raise ValueError(f"Invalid conversion_type {conversion_type!r}. Must be one of {_VALID_CONVERSIONS}")

    coord_dtype = dtype if conversion_type.startswith("euclid") else torch.int32
    if isinstance(coord, Tensor):
        coord_t = coord.to(dtype=coord_dtype, device=device)
    else:
        coord_t = torch.tensor(coord, dtype=coord_dtype, device=device)

    radius_t: Tensor | None = None
    if hex_radius is not None:
        if isinstance(hex_radius, Tensor):
            radius_t = hex_radius.to(dtype=dtype, device=device)
        else:
            radius_t = torch.tensor(hex_radius, dtype=dtype, device=device)
        while radius_t.dim() < coord_t.dim() - 1:
            radius_t = radius_t.unsqueeze(0)

    def _inter_center_distance() -> tuple[Tensor, Tensor]:
        assert radius_t is not None
        return radius_t * 1.5, radius_t * math.sqrt(3.0)

    if conversion_type == "offset2euclid":
        if radius_t is None:
            raise ValueError("hex_radius must be specified for 'offset2euclid'")
        col, row = coord_t[..., 0], coord_t[..., 1]
        dist_x, dist_y = _inter_center_distance()
        x = col.to(dtype) * dist_x
        y = row.to(dtype) * dist_y + (col % 2).to(dtype) * dist_y / 2.0
        return torch.stack([x, y], dim=-1)

    if conversion_type == "euclid2offset":
        if radius_t is None:
            raise ValueError("hex_radius must be specified for 'euclid2offset'")
        x, y = coord_t[..., 0], coord_t[..., 1]
        dist_x, dist_y = _inter_center_distance()
        col = x / dist_x
        row = (y - (col % 2) * dist_y / 2.0) / dist_y
        return torch.stack([col.to(torch.int32), row.to(torch.int32)], dim=-1)

    if conversion_type == "euclid2axial":
        if radius_t is None:
            raise ValueError("hex_radius must be specified for 'euclid2axial'")
        offset = convert_hex_coord(coord_t, "euclid2offset", hex_radius=radius_t, dtype=dtype, device=device)
        return convert_hex_coord(offset, "offset2axial", dtype=dtype, device=device)

    if conversion_type == "offset2axial":
        col, row = coord_t[..., 0], coord_t[..., 1]
        q = col.to(torch.int32)
        r = row - ((col - (col % 2)) // 2).to(torch.int32)
        return torch.stack([q, r], dim=-1)

    if conversion_type == "axial2offset":
        q, r = coord_t[..., 0], coord_t[..., 1]
        col = q.to(torch.int32)
        row = r + ((q - (q % 2)) // 2).to(torch.int32)
        return torch.stack([col, row], dim=-1)

    # axial2euclid
    offset = convert_hex_coord(coord_t, "axial2offset", dtype=dtype, device=device)
    return convert_hex_coord(offset, "offset2euclid", hex_radius=radius_t, dtype=dtype, device=device)


class Hexagon:
    """A single flat-top hexagon placed in a hexagonal grid.

    :param radius: Distance between the hexagon center and any corner [m].
    :param coord: Center coordinates `[2]` in ``coord_type`` representation.
    :param coord_type: One of ``"offset"``, ``"axial"`` or ``"euclid"``.
    :param dtype: Floating-point dtype for Euclidean coordinates and radius.
    :param device: Target device.
    """

    def __init__(
        self,
        radius: float,
        coord: list | tuple | Tensor,
        coord_type: str = "offset",
        dtype: torch.dtype = torch.float32,
        device: Device = None,
    ) -> None:
        if coord_type not in ("offset", "axial", "euclid"):
            raise ValueError(f"Invalid coord_type {coord_type!r}; expected 'offset', 'axial', or 'euclid'")

        self.dtype = dtype
        self.device = device
        self._coord_offset: Tensor | None = None
        self._coord_axial: Tensor | None = None
        self._coord_euclid: Tensor | None = None
        self._radius = torch.tensor(radius, dtype=dtype, device=device)

        if coord_type == "offset":
            self.coord_offset = coord
        elif coord_type == "axial":
            self.coord_axial = coord
        else:
            self.coord_euclid = coord

        self._neighbor_axial_directions = torch.tensor(
            _NEIGHBOR_AXIAL_DIRECTIONS, dtype=torch.int32, device=device
        )

    @property
    def coord_offset(self) -> Tensor:
        """Offset coordinates `[2]`, `torch.int32`."""
        assert self._coord_offset is not None
        return self._coord_offset

    @coord_offset.setter
    def coord_offset(self, value: list | tuple | Tensor) -> None:
        if isinstance(value, Tensor):
            self._coord_offset = value.to(dtype=torch.int32, device=self.device)
        else:
            self._coord_offset = torch.tensor(value, dtype=torch.int32, device=self.device)
        self._coord_axial = convert_hex_coord(
            self._coord_offset, "offset2axial", dtype=self.dtype, device=self.device
        )
        self._coord_euclid = convert_hex_coord(
            self._coord_offset, "offset2euclid", hex_radius=self._radius, dtype=self.dtype, device=self.device
        )

    @property
    def coord_axial(self) -> Tensor:
        """Axial coordinates `[2]`, `torch.int32`."""
        assert self._coord_axial is not None
        return self._coord_axial

    @coord_axial.setter
    def coord_axial(self, value: list | tuple | Tensor) -> None:
        if isinstance(value, Tensor):
            self._coord_axial = value.to(dtype=torch.int32, device=self.device)
        else:
            self._coord_axial = torch.tensor(value, dtype=torch.int32, device=self.device)
        self._coord_offset = convert_hex_coord(
            self._coord_axial, "axial2offset", dtype=self.dtype, device=self.device
        )
        self._coord_euclid = convert_hex_coord(
            self._coord_offset, "offset2euclid", hex_radius=self._radius, dtype=self.dtype, device=self.device
        )

    @property
    def coord_euclid(self) -> Tensor:
        """Euclidean center coordinates `[2]`, `self.dtype`."""
        assert self._coord_euclid is not None
        return self._coord_euclid

    @coord_euclid.setter
    def coord_euclid(self, value: list | tuple | Tensor) -> None:
        if isinstance(value, Tensor):
            val = value.to(dtype=self.dtype, device=self.device)
        else:
            val = torch.tensor(value, dtype=self.dtype, device=self.device)
        self._coord_offset = convert_hex_coord(
            val, "euclid2offset", hex_radius=self._radius, dtype=self.dtype, device=self.device
        )
        # Snap back to the exact grid center.
        self._coord_euclid = convert_hex_coord(
            self._coord_offset, "offset2euclid", hex_radius=self._radius, dtype=self.dtype, device=self.device
        )
        self._coord_axial = convert_hex_coord(
            self._coord_offset, "offset2axial", dtype=self.dtype, device=self.device
        )

    @property
    def radius(self) -> Tensor:
        """Hexagon radius (center to corner) [m]."""
        return self._radius

    @radius.setter
    def radius(self, value: float) -> None:
        self._radius = torch.tensor(value, dtype=self.dtype, device=self.device)
        if self._coord_offset is not None:
            self._coord_euclid = convert_hex_coord(
                self._coord_offset,
                "offset2euclid",
                hex_radius=self._radius,
                dtype=self.dtype,
                device=self.device,
            )

    def corners(self) -> Tensor:
        """Euclidean coordinates `[6, 2]` of the 6 corners."""
        angles = torch.arange(6, dtype=self.dtype, device=self.device) * (math.pi / 3.0)
        offsets = torch.stack([self._radius * torch.cos(angles), self._radius * torch.sin(angles)], dim=1)
        return self.coord_euclid.unsqueeze(0) + offsets

    def neighbor(self, axial_direction_idx: int) -> "Hexagon":
        """Neighboring hexagon in axial direction `axial_direction_idx` in `{0..5}`."""
        direction = self._neighbor_axial_directions[axial_direction_idx]
        neighbor_axial = [
            int((self.coord_axial[0] + direction[0]).item()),
            int((self.coord_axial[1] + direction[1]).item()),
        ]
        return Hexagon(
            radius=float(self._radius.item()),
            coord=neighbor_axial,
            coord_type="axial",
            dtype=self.dtype,
            device=self.device,
        )

    def coord_dict(self) -> dict[str, Tensor]:
        """Dictionary with keys ``"euclid"``, ``"offset"``, and ``"axial"``."""
        return {
            "euclid": self.coord_euclid,
            "offset": self.coord_offset,
            "axial": self.coord_axial,
        }

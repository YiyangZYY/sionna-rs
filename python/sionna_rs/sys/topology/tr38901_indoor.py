"""3GPP TR 38.901 indoor office (InH) and indoor factory (InF) topologies.

Follows `IndoorFactoryTopology`, `gen_tr38901_indoor_office_topology`,
`gen_tr38901_indoor_factory_topology` and their rectangular-lattice helpers in
Sionna 2.2.1's `sionna/sys/topology.py` (kind a, plain PyTorch), implementing
Tables 7.2-2, 7.2-4, 7.8-1, and 7.8-7 of TR 38.901.
"""

import math
import warnings

import torch
from torch import Tensor

from sionna_rs.sys.topology.hexagon import Device

__all__ = [
    "IndoorFactoryTopology",
    "gen_tr38901_indoor_office_topology",
    "gen_tr38901_indoor_factory_topology",
]

_FACTORY_ALIASES = {
    "sl": "sl",
    "inf-sl": "sl",
    "sparse-low": "sl",
    "sparse-clutter-low-bs": "sl",
    "dl": "dl",
    "inf-dl": "dl",
    "dense-low": "dl",
    "dense-clutter-low-bs": "dl",
    "sh": "sh",
    "inf-sh": "sh",
    "sparse-high": "sh",
    "sparse-clutter-high-bs": "sh",
    "dh": "dh",
    "inf-dh": "dh",
    "dense-high": "dh",
    "dense-clutter-high-bs": "dh",
}

_FACTORY_DEFAULTS = {
    "sl": dict(hall_length=120.0, hall_width=60.0, hall_height=10.0, bs_spacing=20.0, bs_height=1.5, ut_height=1.5),
    "dl": dict(hall_length=300.0, hall_width=150.0, hall_height=10.0, bs_spacing=50.0, bs_height=1.5, ut_height=1.5),
    "sh": dict(hall_length=300.0, hall_width=150.0, hall_height=10.0, bs_spacing=50.0, bs_height=8.0, ut_height=1.5),
    "dh": dict(hall_length=120.0, hall_width=60.0, hall_height=10.0, bs_spacing=20.0, bs_height=8.0, ut_height=1.5),
}


def _tr38901_rectangular_site_positions(
    length: float,
    width: float,
    spacing: float,
    dtype: torch.dtype,
    device: Device,
) -> Tensor:
    """Centered rectangular BS lattice `[num_sites, 2]` [m]."""
    if length <= 0.0:
        raise ValueError("`length` must be positive")
    if width <= 0.0:
        raise ValueError("`width` must be positive")
    if spacing <= 0.0:
        raise ValueError("`spacing` must be positive")

    num_x = max(1, int(math.floor(length / spacing)))
    num_y = max(1, int(math.floor(width / spacing)))
    x_margin = 0.5 * (length - (num_x - 1) * spacing)
    y_margin = 0.5 * (width - (num_y - 1) * spacing)
    x = x_margin + spacing * torch.arange(num_x, dtype=dtype, device=device)
    y = y_margin + spacing * torch.arange(num_y, dtype=dtype, device=device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)


def _tr38901_drop_rectangular_ut_xy(
    batch_size: int,
    num_ut: int,
    length: float,
    width: float,
    site_positions: Tensor,
    min_distance: float,
    dtype: torch.dtype,
    device: Device,
    generator: torch.Generator | None,
) -> Tensor:
    """Drop UTs uniformly in `[0, length] x [0, width]` at distance `>= min_distance` from all sites."""
    if batch_size <= 0:
        raise ValueError("`batch_size` must be positive")
    if num_ut <= 0:
        raise ValueError("`num_ut` must be positive")
    if min_distance < 0.0:
        raise ValueError("`min_distance` must be non-negative")

    xy_flat = torch.empty(batch_size * num_ut, 2, dtype=dtype, device=device)
    active = torch.ones(batch_size * num_ut, dtype=torch.bool, device=device)
    min_distance_t = torch.tensor(min_distance, dtype=dtype, device=device)

    for _ in range(10000):
        active_idx = torch.where(active)[0]
        if active_idx.numel() == 0:
            return xy_flat.reshape(batch_size, num_ut, 2)

        count = active_idx.numel()
        samples = torch.empty(count, 2, dtype=dtype, device=device)
        samples[:, 0] = length * torch.rand(count, dtype=dtype, device=device, generator=generator)
        samples[:, 1] = width * torch.rand(count, dtype=dtype, device=device, generator=generator)

        if min_distance <= 0.0:
            ok = torch.ones(count, dtype=torch.bool, device=device)
        else:
            distance = torch.linalg.norm(samples.unsqueeze(1) - site_positions.unsqueeze(0), dim=-1)
            ok = distance.min(dim=-1).values >= min_distance_t

        accepted = active_idx[ok]
        xy_flat[accepted] = samples[ok]
        active[accepted] = False

    raise RuntimeError("Failed to drop UTs satisfying the minimum distance")


def _tr38901_unwrapped_virtual_bs_locations(bs_loc: Tensor, num_ut: int) -> Tensor:
    """Broadcast unwrapped BS locations to `[batch_size, num_bs, num_ut, 3]`."""
    return bs_loc.unsqueeze(2).expand(-1, -1, num_ut, -1).clone()


def _tr38901_factory_defaults(factory_scenario: str) -> tuple[str, dict[str, float]]:
    key = factory_scenario.strip().lower().replace("_", "-").replace(" ", "-")
    if key not in _FACTORY_ALIASES:
        raise ValueError(
            "`factory_scenario` must be one of 'SL', 'DL', 'SH', or 'DH'. "
            "InF-HH is not part of the TR 38.901 Table 7.8-7 calibration topology."
        )
    canon = _FACTORY_ALIASES[key]
    return canon.upper(), _FACTORY_DEFAULTS[canon]


# ------------------------------------------------------------------------------
# Indoor office (InH)


def gen_tr38901_indoor_office_topology(
    batch_size: int,
    num_ut_per_sector: int,
    room_length: float = 120.0,
    room_width: float = 50.0,
    room_height: float = 3.0,
    isd: float = 20.0,
    bs_height: float | None = None,
    ut_height: float = 1.0,
    min_bs_ut_dist: float = 0.0,
    return_site_positions: bool = False,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
    generator: torch.Generator | None = None,
) -> tuple:
    """Generate a TR 38.901 indoor-office (InH) topology (Tables 7.2-2, 7.8-1).

    Returns a 9-tuple ``(ut_loc, bs_loc, ut_orientations, bs_orientations,
    ut_velocities, in_state, None, bs_virtual_loc, bs_site_ids)``, or
    ``(topology, site_positions)`` if ``return_site_positions=True``.
    """
    if bs_height is None:
        bs_height = room_height

    site_positions = _tr38901_rectangular_site_positions(room_length, room_width, isd, dtype, device)
    num_sites = site_positions.shape[0]
    num_sectors = 3
    num_bs = num_sites * num_sectors
    num_ut = num_bs * num_ut_per_sector

    ut_xy = _tr38901_drop_rectangular_ut_xy(
        batch_size, num_ut, room_length, room_width, site_positions, min_bs_ut_dist, dtype, device, generator
    )
    ut_loc = torch.cat(
        [ut_xy, torch.full((batch_size, num_ut, 1), ut_height, dtype=dtype, device=device)], dim=-1
    )

    bs_site_loc = torch.cat(
        [site_positions, torch.full((num_sites, 1), bs_height, dtype=dtype, device=device)], dim=-1
    )
    bs_loc = bs_site_loc.repeat_interleave(num_sectors, dim=0).unsqueeze(0).expand(batch_size, -1, -1).clone()

    sector_yaws = torch.deg2rad(torch.tensor([30.0, 150.0, 270.0], dtype=dtype, device=device))
    bs_yaw = sector_yaws.repeat(num_sites).reshape(1, num_bs, 1).expand(batch_size, -1, -1)
    bs_orientations = torch.cat(
        [bs_yaw, torch.zeros(batch_size, num_bs, 2, dtype=dtype, device=device)], dim=-1
    )

    ut_orientations = torch.zeros(batch_size, num_ut, 3, dtype=dtype, device=device)
    ut_velocities = torch.zeros(batch_size, num_ut, 3, dtype=dtype, device=device)
    in_state = torch.ones(batch_size, num_ut, dtype=torch.bool, device=device)
    bs_virtual_loc = _tr38901_unwrapped_virtual_bs_locations(bs_loc, num_ut)
    bs_site_ids = torch.arange(num_sites, dtype=torch.int64, device=device).repeat_interleave(num_sectors)

    output = (
        ut_loc,
        bs_loc,
        ut_orientations,
        bs_orientations,
        ut_velocities,
        in_state,
        None,
        bs_virtual_loc,
        bs_site_ids,
    )
    if return_site_positions:
        return output, site_positions
    return output


# ------------------------------------------------------------------------------
# Indoor factory (InF)


class IndoorFactoryTopology(tuple):
    """Tuple-compatible indoor-factory topology carrying InF scenario metadata.

    Contains the 9 entries accepted by `InF.set_topology`, plus
    `factory_scenario` and `hall_dimensions`. Call `set_topology(channel_model)`
    to validate those against an `InF` channel model before applying.
    """

    def __new__(
        cls,
        values: tuple,
        factory_scenario: str,
        hall_dimensions: tuple[float, float, float],
        warn_on_unpack: bool = False,
    ) -> "IndoorFactoryTopology":
        instance = super().__new__(cls, values)
        instance._factory_scenario = factory_scenario
        instance._hall_dimensions = hall_dimensions
        instance._warn_on_unpack = warn_on_unpack
        return instance

    @property
    def factory_scenario(self) -> str:
        """Canonical InF sub-scenario (``"SL"``, ``"DL"``, ``"SH"``, or ``"DH"``)."""
        return self._factory_scenario

    @property
    def hall_dimensions(self) -> tuple[float, float, float]:
        """Hall dimensions ``(length, width, height)`` [m]."""
        return self._hall_dimensions

    def __iter__(self):
        if self._warn_on_unpack:
            warnings.warn(
                "Directly unpacking an IndoorFactoryTopology with non-default "
                "hall dimensions bypasses InF hall-dimension validation. Use "
                "topology.set_topology(channel_model) instead.",
                UserWarning,
                stacklevel=2,
            )
        return super().__iter__()

    def __getnewargs_ex__(self) -> tuple:
        return (
            (self[:], self.factory_scenario, self.hall_dimensions, self._warn_on_unpack),
            {},
        )

    def set_topology(self, channel_model: object) -> None:
        """Validate `factory_scenario` and `hall_dimensions` and apply to `channel_model`."""
        scenario = getattr(channel_model, "scenario", None)
        if scenario is None:
            scenario = getattr(channel_model, "_scenario", None)
        setter = getattr(channel_model, "set_topology", None)
        if (
            scenario is None
            or not callable(setter)
            or not hasattr(scenario, "factory_scenario")
            or not hasattr(scenario, "hall_dimensions")
        ):
            raise TypeError("`channel_model` must be an InF channel model")

        channel_factory_scenario = str(scenario.factory_scenario).upper()
        if channel_factory_scenario != self.factory_scenario:
            raise ValueError(
                f"The InF channel model uses factory scenario '{channel_factory_scenario}', "
                f"but the topology was generated for '{self.factory_scenario}'."
            )

        channel_hall_dims = torch.as_tensor(scenario.hall_dimensions)
        expected_hall_dims = torch.tensor(
            self.hall_dimensions,
            dtype=channel_hall_dims.dtype,
            device=channel_hall_dims.device,
        )
        if channel_hall_dims.shape != expected_hall_dims.shape or not torch.equal(
            channel_hall_dims, expected_hall_dims
        ):
            actual = channel_hall_dims.detach().cpu().tolist()
            raise ValueError(
                f"The InF channel model uses hall_dimensions={actual}, but the topology was "
                f"generated with hall_dimensions={self.hall_dimensions}. Construct InF with "
                "hall_dimensions=topology.hall_dimensions."
            )

        setter(*self[:])


def gen_tr38901_indoor_factory_topology(
    factory_scenario: str,
    batch_size: int,
    num_ut: int,
    hall_length: float | None = None,
    hall_width: float | None = None,
    hall_height: float | None = None,
    bs_spacing: float | None = None,
    bs_height: float | None = None,
    ut_height: float | None = None,
    min_bs_ut_dist: float = 1.0,
    return_site_positions: bool = False,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
    generator: torch.Generator | None = None,
) -> IndoorFactoryTopology | tuple[IndoorFactoryTopology, Tensor]:
    """Generate a TR 38.901 indoor-factory (InF) topology (Tables 7.2-4, 7.8-7).

    Returns an `IndoorFactoryTopology` (9-tuple), or ``(topology, site_positions)``
    if ``return_site_positions=True``.
    """
    canon_scenario, defaults = _tr38901_factory_defaults(factory_scenario)
    default_hall_dims = (defaults["hall_length"], defaults["hall_width"], defaults["hall_height"])

    hall_length = defaults["hall_length"] if hall_length is None else hall_length
    hall_width = defaults["hall_width"] if hall_width is None else hall_width
    hall_height = defaults["hall_height"] if hall_height is None else hall_height
    bs_spacing = defaults["bs_spacing"] if bs_spacing is None else bs_spacing
    bs_height = defaults["bs_height"] if bs_height is None else bs_height
    ut_height = defaults["ut_height"] if ut_height is None else ut_height

    if hall_height <= 0.0:
        raise ValueError("`hall_height` must be positive")
    hall_dimensions = (float(hall_length), float(hall_width), float(hall_height))

    site_positions = _tr38901_rectangular_site_positions(hall_length, hall_width, bs_spacing, dtype, device)
    num_bs = site_positions.shape[0]

    ut_xy = _tr38901_drop_rectangular_ut_xy(
        batch_size, num_ut, hall_length, hall_width, site_positions, min_bs_ut_dist, dtype, device, generator
    )
    ut_loc = torch.cat(
        [ut_xy, torch.full((batch_size, num_ut, 1), ut_height, dtype=dtype, device=device)], dim=-1
    )

    bs_loc_single = torch.cat(
        [site_positions, torch.full((num_bs, 1), bs_height, dtype=dtype, device=device)], dim=-1
    )
    bs_loc = bs_loc_single.unsqueeze(0).expand(batch_size, -1, -1).clone()

    ut_orientations = torch.zeros(batch_size, num_ut, 3, dtype=dtype, device=device)
    bs_orientations = torch.zeros(batch_size, num_bs, 3, dtype=dtype, device=device)
    ut_velocities = torch.zeros(batch_size, num_ut, 3, dtype=dtype, device=device)
    in_state = torch.ones(batch_size, num_ut, dtype=torch.bool, device=device)
    bs_virtual_loc = _tr38901_unwrapped_virtual_bs_locations(bs_loc, num_ut)
    bs_site_ids = torch.arange(num_bs, dtype=torch.int64, device=device)

    output = IndoorFactoryTopology(
        (
            ut_loc,
            bs_loc,
            ut_orientations,
            bs_orientations,
            ut_velocities,
            in_state,
            None,
            bs_virtual_loc,
            bs_site_ids,
        ),
        canon_scenario,
        hall_dimensions,
        hall_dimensions != default_hall_dims,
    )
    if return_site_positions:
        return output, site_positions
    return output

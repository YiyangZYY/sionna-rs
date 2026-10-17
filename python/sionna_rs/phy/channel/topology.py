"""3GPP single-sector topologies: scenario defaults and random UT drops.

Follows `set_3gpp_scenario_parameters`, `drop_uts_in_sector`, `relocate_uts`,
`random_ut_properties`, `generate_uts_topology`, `gen_single_sector_topology`
and `gen_single_sector_topology_interferers` in Sionna 2.2.1's
`sionna/phy/channel/utils.py` (kind a, plain PyTorch). The random draws use
`generator`, so they follow the same distributions as Sionna but not its
sample values.
"""

import math

import torch
from torch import Tensor

__all__ = [
    "set_3gpp_scenario_parameters",
    "drop_uts_in_sector",
    "relocate_uts",
    "random_ut_properties",
    "generate_uts_topology",
    "gen_single_sector_topology",
    "gen_single_sector_topology_interferers",
]

Device = torch.device | str | None

# Distances and heights in m, velocities in m/s (3GPP TR 38.901, Table 7.2-1).
_SCENARIOS = {
    "umi": dict(min_bs_ut_dist=10.0, isd=200.0, bs_height=10.0, indoor_probability=0.8,
                min_ut_velocity=0.0, max_ut_velocity=0.0),
    "umi-calibration": dict(min_bs_ut_dist=10.0, isd=200.0, bs_height=10.0, indoor_probability=0.8,
                            min_ut_velocity=3.0 / 3.6, max_ut_velocity=3.0 / 3.6),
    "uma": dict(min_bs_ut_dist=35.0, isd=500.0, bs_height=25.0, indoor_probability=0.8,
                min_ut_velocity=0.0, max_ut_velocity=0.0),
    "uma-calibration": dict(min_bs_ut_dist=35.0, isd=500.0, bs_height=25.0, indoor_probability=0.8,
                            min_ut_velocity=3.0 / 3.6, max_ut_velocity=3.0 / 3.6),
    "rma": dict(min_bs_ut_dist=35.0, isd=5000.0, bs_height=35.0, indoor_probability=0.5,
                min_ut_velocity=0.0, max_ut_velocity=0.0),
}
_PARAMS = ("min_bs_ut_dist", "isd", "bs_height", "min_ut_height", "max_ut_height",
           "indoor_probability", "min_ut_velocity", "max_ut_velocity")


def set_3gpp_scenario_parameters(
    scenario: str,
    min_bs_ut_dist: float | None = None,
    isd: float | None = None,
    bs_height: float | None = None,
    min_ut_height: float | None = None,
    max_ut_height: float | None = None,
    indoor_probability: float | None = None,
    min_ut_velocity: float | None = None,
    max_ut_velocity: float | None = None,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
) -> tuple[Tensor, ...]:
    """Scenario parameters as eight scalar tensors, in the order of the arguments.

    Each `None` argument takes the default of `scenario`, one of "umi", "uma",
    "rma", "umi-calibration" or "uma-calibration". UT heights default to 1.5 m.
    """
    if scenario not in _SCENARIOS:
        raise ValueError(f"scenario must be one of {', '.join(_SCENARIOS)}, got {scenario!r}")
    defaults = {**_SCENARIOS[scenario], "min_ut_height": 1.5, "max_ut_height": 1.5}
    given = (min_bs_ut_dist, isd, bs_height, min_ut_height, max_ut_height,
             indoor_probability, min_ut_velocity, max_ut_velocity)
    return tuple(
        torch.tensor(defaults[name] if value is None else value, dtype=dtype, device=device)
        for name, value in zip(_PARAMS, given)
    )


def drop_uts_in_sector(
    batch_size: int,
    num_ut: int,
    min_bs_ut_dist,
    isd,
    bs_height: float = 0.0,
    ut_height: float = 0.0,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """UT positions `[batch_size, num_ut, 2]` uniform over a 120-degree sector.

    The BS sits at the origin; the sector spans angles 0 to 2 pi/3 and is the
    hexagon third bounded by `isd / 2`, minus the disc closer than
    `min_bs_ut_dist` (3D distance, so at least the height difference).
    """
    d_min = torch.as_tensor(min_bs_ut_dist, dtype=dtype, device=device)
    dh = float(bs_height) - float(ut_height)
    d_min = torch.clamp(d_min, min=abs(dh))
    r = torch.as_tensor(isd, dtype=dtype, device=device) * 0.5
    r_min2 = d_min**2 - dh**2

    # Angle within one half of the sector, measured from the half's centre line.
    shape = (batch_size, num_ut)
    alpha_half = torch.rand(shape, dtype=dtype, device=device, generator=generator)
    alpha_half = alpha_half * (math.pi / 3.0) - math.pi / 6.0
    # The hexagon edge lies at distance r / cos(alpha) along that angle. Drawing
    # the *squared* distance uniformly makes the density uniform over the area.
    r_max = r / torch.cos(alpha_half)
    u = torch.rand(shape, dtype=dtype, device=device, generator=generator)
    distance = torch.sqrt(r_min2 + u * (r_max**2 - r_min2))

    # Put each UT in the lower (centred on pi/6) or upper (pi/2) half.
    side = (torch.rand(shape, dtype=dtype, device=device, generator=generator) < 0.5).to(dtype)
    alpha = alpha_half + (2.0 * side + 1.0) * (math.pi / 6.0)
    return torch.stack([distance * torch.cos(alpha), distance * torch.sin(alpha)], dim=-1)


def relocate_uts(ut_loc: Tensor, sector_id, cell_loc) -> Tensor:
    """Rotates `ut_loc [batch, num_ut, 2]` by `sector_id * 2 pi/3`, then shifts it to `cell_loc`.

    :param sector_id: 0, 1 or 2; scalar, `[num_ut]` or `[batch, num_ut]`.
    :param cell_loc: `[2]`, `[num_ut, 2]` or `[batch, num_ut, 2]` cell centres.
    """
    angle = torch.as_tensor(sector_id, dtype=ut_loc.dtype, device=ut_loc.device) * (2.0 * math.pi / 3.0)
    cos, sin = torch.cos(angle), torch.sin(angle)
    x, y = ut_loc[..., 0], ut_loc[..., 1]
    rotated = torch.stack([cos * x - sin * y, sin * x + cos * y], dim=-1)
    return rotated + torch.as_tensor(cell_loc, dtype=ut_loc.dtype, device=ut_loc.device)


def random_ut_properties(
    batch_size: int,
    num_ut: int,
    indoor_probability,
    min_ut_velocity,
    max_ut_velocity,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Random UT orientations, velocities and indoor states.

    :return: `ut_orientations [batch, num_ut, 3]` (bearing, downtilt, slant, each
        uniform in `[-pi/2, pi/2)`), `ut_velocities [batch, num_ut, 3]` (horizontal,
        uniform direction, speed uniform in `[min, max)`), and `in_state [batch, num_ut]`
        (bool, true with `indoor_probability`).
    """
    shape = (batch_size, num_ut)

    def uniform(low, high):
        return torch.rand(shape, dtype=dtype, device=device, generator=generator) * (high - low) + low

    in_state = torch.rand(shape, dtype=dtype, device=device, generator=generator) < indoor_probability
    vel_angle = uniform(-math.pi, math.pi)
    vel_norm = uniform(min_ut_velocity, max_ut_velocity)
    ut_velocities = torch.stack(
        [vel_norm * torch.cos(vel_angle), vel_norm * torch.sin(vel_angle), torch.zeros_like(vel_norm)],
        dim=-1,
    )
    ut_orientations = torch.stack([uniform(-math.pi / 2, math.pi / 2) for _ in range(3)], dim=-1)
    return ut_orientations, ut_velocities, in_state


def generate_uts_topology(
    batch_size: int,
    num_ut: int,
    drop_area: str,
    cell_loc_xy,
    min_bs_ut_dist,
    isd,
    min_ut_height,
    max_ut_height,
    indoor_probability,
    min_ut_velocity,
    max_ut_velocity,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Drops UTs in the first sector ("sector") or a random sector of each cell ("cell").

    :param cell_loc_xy: cell centres, `[2]` or broadcastable to `[batch, num_ut, 2]`.
    :return: `ut_loc [batch, num_ut, 3]`, `ut_orientations`, `ut_velocities`, `in_state`.
    """
    if drop_area not in ("sector", "cell"):
        raise ValueError(f"drop_area must be 'sector' or 'cell', got {drop_area!r}")
    ut_loc_xy = drop_uts_in_sector(batch_size, num_ut, min_bs_ut_dist, isd,
                                   dtype=dtype, device=device, generator=generator)
    if drop_area == "sector":
        sectors = 0
    else:
        sectors = torch.randint(0, 3, (batch_size, num_ut), device=device, generator=generator)
    ut_loc_xy = relocate_uts(ut_loc_xy, sectors, cell_loc_xy)
    u = torch.rand(batch_size, num_ut, 1, dtype=dtype, device=device, generator=generator)
    ut_loc_z = u * (max_ut_height - min_ut_height) + min_ut_height
    ut_loc = torch.cat([ut_loc_xy, ut_loc_z], dim=-1)
    props = random_ut_properties(batch_size, num_ut, indoor_probability, min_ut_velocity,
                                 max_ut_velocity, dtype=dtype, device=device, generator=generator)
    return (ut_loc, *props)


def _serving_bs(batch_size: int, isd: Tensor, min_bs_ut_dist: Tensor, bs_height: Tensor):
    """BS at `(0, 0, bs_height)`, yaw pi/3, tilted down towards the sector centre."""
    zeros = torch.zeros(batch_size, 1, dtype=isd.dtype, device=isd.device)
    bs_loc = torch.stack([zeros, zeros, bs_height.expand(batch_size, 1)], dim=-1)
    sector_center = (min_bs_ut_dist + 0.5 * isd) * 0.5
    downtilt = 0.5 * math.pi - torch.atan(sector_center / bs_height)
    yaw = torch.full_like(zeros, math.pi / 3.0)
    bs_orientation = torch.stack([yaw, downtilt.expand(batch_size, 1), zeros], dim=-1)
    return bs_loc, bs_orientation


def gen_single_sector_topology(
    batch_size: int,
    num_ut: int,
    scenario: str,
    min_bs_ut_dist: float | None = None,
    isd: float | None = None,
    bs_height: float | None = None,
    min_ut_height: float | None = None,
    max_ut_height: float | None = None,
    indoor_probability: float | None = None,
    min_ut_velocity: float | None = None,
    max_ut_velocity: float | None = None,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """One BS serving one sector with `num_ut` UTs dropped in it.

    :return: `ut_loc [batch, num_ut, 3]`, `bs_loc [batch, 1, 3]`,
        `ut_orientations [batch, num_ut, 3]`, `bs_orientation [batch, 1, 3]`,
        `ut_velocities [batch, num_ut, 3]`, `in_state [batch, num_ut]`.
    """
    (d_min, isd_t, bs_h, ut_h_min, ut_h_max, p_in, v_min, v_max) = set_3gpp_scenario_parameters(
        scenario, min_bs_ut_dist, isd, bs_height, min_ut_height, max_ut_height,
        indoor_probability, min_ut_velocity, max_ut_velocity, dtype=dtype, device=device)
    bs_loc, bs_orientation = _serving_bs(batch_size, isd_t, d_min, bs_h)
    ut_loc, ut_orientations, ut_velocities, in_state = generate_uts_topology(
        batch_size, num_ut, "sector", torch.zeros(2, dtype=dtype, device=device), d_min, isd_t,
        ut_h_min, ut_h_max, p_in, v_min, v_max, dtype=dtype, device=device, generator=generator)
    return ut_loc, bs_loc, ut_orientations, bs_orientation, ut_velocities, in_state


def gen_single_sector_topology_interferers(
    batch_size: int,
    num_ut: int,
    num_interferer: int,
    scenario: str,
    min_bs_ut_dist: float | None = None,
    isd: float | None = None,
    bs_height: float | None = None,
    min_ut_height: float | None = None,
    max_ut_height: float | None = None,
    indoor_probability: float | None = None,
    min_ut_velocity: float | None = None,
    max_ut_velocity: float | None = None,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Like `gen_single_sector_topology`, plus `num_interferer` UTs in the two neighbouring cells.

    The interferers are dropped in a random sector of the cell centred at
    `(0, isd)` or `(isd cos pi/6, isd sin pi/6)`, and appended after the
    `num_ut` served UTs along dimension 1.
    """
    (d_min, isd_t, bs_h, ut_h_min, ut_h_max, p_in, v_min, v_max) = set_3gpp_scenario_parameters(
        scenario, min_bs_ut_dist, isd, bs_height, min_ut_height, max_ut_height,
        indoor_probability, min_ut_velocity, max_ut_velocity, dtype=dtype, device=device)
    bs_loc, bs_orientation = _serving_bs(batch_size, isd_t, d_min, bs_h)
    served = generate_uts_topology(
        batch_size, num_ut, "sector", torch.zeros(2, dtype=dtype, device=device), d_min, isd_t,
        ut_h_min, ut_h_max, p_in, v_min, v_max, dtype=dtype, device=device, generator=generator)

    zero = torch.zeros((), dtype=dtype, device=device)
    centers = torch.stack([
        torch.stack([zero, isd_t]),
        torch.stack([isd_t * math.cos(math.pi / 6), isd_t * math.sin(math.pi / 6)]),
    ])
    cell = torch.randint(0, 2, (batch_size, num_interferer), device=device, generator=generator)
    interferers = generate_uts_topology(
        batch_size, num_interferer, "cell", centers[cell], d_min, isd_t,
        ut_h_min, ut_h_max, p_in, v_min, v_max, dtype=dtype, device=device, generator=generator)

    ut_loc, ut_orientations, ut_velocities, in_state = (
        torch.cat([s, i], dim=1) for s, i in zip(served, interferers))
    return ut_loc, bs_loc, ut_orientations, bs_orientation, ut_velocities, in_state

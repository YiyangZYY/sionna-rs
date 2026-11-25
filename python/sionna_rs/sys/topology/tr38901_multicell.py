"""3GPP TR 38.901 multi-cell calibration topology (UMi, UMa, RMa).

Follows `gen_tr38901_multicell_topology` and its layout/wraparound helpers in
Sionna 2.2.1's `sionna/sys/topology.py` (kind a, plain PyTorch), implementing
Tables 7.8-1, 7.8-2 (UMi/UMa) and Table 7.2-3 (RMa) of TR 38.901.
"""

import math

import torch
from torch import Tensor

from sionna_rs.sys.topology.hexagon import Device

__all__ = ["gen_tr38901_multicell_topology"]

_CALIBRATION_DEFAULTS = {
    # (isd [m], bs_height [m], min_bs_ut_dist [m], indoor_probability)
    "umi": (200.0, 10.0, 10.0, 0.8),
    "uma": (500.0, 25.0, 35.0, 0.8),
    "rma": (5000.0, 35.0, 35.0, 0.5),
}


def _tr38901_calibration_defaults(
    scenario: str,
    isd: float | None,
    bs_height: float | None,
    min_bs_ut_dist: float | None,
    indoor_probability: float | None,
) -> tuple[float, float, float, float]:
    key = scenario.lower().replace("-calibration", "")
    if key not in _CALIBRATION_DEFAULTS:
        raise ValueError("`scenario` must be one of 'umi', 'uma', or 'rma'")
    d_isd, d_bs_h, d_min_d, d_p_in = _CALIBRATION_DEFAULTS[key]
    return (
        d_isd if isd is None else isd,
        d_bs_h if bs_height is None else bs_height,
        d_min_d if min_bs_ut_dist is None else min_bs_ut_dist,
        d_p_in if indoor_probability is None else indoor_probability,
    )


def _tr38901_site_positions(
    num_rings: int,
    isd: float,
    dtype: torch.dtype,
    device: Device,
) -> Tensor:
    """Spiral 3GPP calibration site centers `[num_sites, 2]` [m]."""
    dirs = (
        torch.tensor(
            [
                [1.0, 0.0],
                [0.5, math.sqrt(3.0) / 2.0],
                [-0.5, math.sqrt(3.0) / 2.0],
                [-1.0, 0.0],
                [-0.5, -math.sqrt(3.0) / 2.0],
                [0.5, -math.sqrt(3.0) / 2.0],
            ],
            dtype=dtype,
            device=device,
        )
        * isd
    )

    positions = [torch.zeros(2, dtype=dtype, device=device)]
    for ring in range(1, num_rings + 1):
        point = ring * dirs[0]
        for side in range(6):
            move_dir = (side + 2) % 6
            for _ in range(ring):
                positions.append(point.clone())
                point = point + dirs[move_dir]
    return torch.stack(positions, dim=0)


def _tr38901_wrap_vectors(
    num_rings: int,
    isd: float,
    dtype: torch.dtype,
    device: Device,
) -> Tensor:
    """Wraparound translation vectors `[num_images, 2]` [m] for 0, 1, or 2 rings."""
    radius = isd / math.sqrt(3.0)
    layer_num = num_rings + 1
    if layer_num == 3:
        values = [
            [0.0, 0.0],
            [0.5 * math.sqrt(3.0), 7.5],
            [4.0 * math.sqrt(3.0), 3.0],
            [3.5 * math.sqrt(3.0), -4.5],
            [-0.5 * math.sqrt(3.0), -7.5],
            [-4.0 * math.sqrt(3.0), -3.0],
            [-3.5 * math.sqrt(3.0), 4.5],
        ]
        cluster = torch.tensor(values, dtype=dtype, device=device) * radius
        return torch.stack([-cluster[:, 1], cluster[:, 0]], dim=-1)
    if layer_num == 2:
        values = [
            [0.0, 0.0],
            [3.0, 2.0 * math.sqrt(3.0)],
            [4.5, -0.5 * math.sqrt(3.0)],
            [1.5, -2.5 * math.sqrt(3.0)],
            [-3.0, -2.0 * math.sqrt(3.0)],
            [-4.5, 0.5 * math.sqrt(3.0)],
            [-1.5, 2.5 * math.sqrt(3.0)],
        ]
        return torch.tensor(values, dtype=dtype, device=device) * radius
    if layer_num == 1:
        return torch.zeros((1, 2), dtype=dtype, device=device)
    raise ValueError("`num_rings` must be 0, 1, or 2")


def _tr38901_drop_sector_ut_batch(
    site_xy: Tensor,
    cell_radius: Tensor,
    min_distance: Tensor,
    boresight: Tensor,
    generator: torch.Generator | None,
) -> Tensor:
    """Drop UTs uniformly in each 120-degree sector / Voronoi hexagon intersection."""
    dtype = site_xy.dtype
    device = site_xy.device
    num_points = site_xy.shape[0]

    # Each sector-Voronoi intersection is a quadrilateral formed by the site and
    # three consecutive hexagon vertices; triangulate from the site.
    vertex_offsets = torch.tensor([-math.pi / 3.0, 0.0, math.pi / 3.0], dtype=dtype, device=device)
    vertex_angles = boresight.unsqueeze(-1) + vertex_offsets
    vertex_vectors = cell_radius * torch.stack(
        [torch.cos(vertex_angles), torch.sin(vertex_angles)], dim=-1
    )
    vertices = site_xy.unsqueeze(1) + vertex_vectors
    edge_1 = vertex_vectors[:, :-1]
    edge_2 = vertex_vectors[:, 1:]
    triangle_areas = 0.5 * torch.abs(edge_1[..., 0] * edge_2[..., 1] - edge_1[..., 1] * edge_2[..., 0])
    cumulative_areas = torch.cumsum(triangle_areas, dim=-1)

    points = torch.empty(num_points, 2, dtype=dtype, device=device)
    active = torch.ones(num_points, dtype=torch.bool, device=device)

    for _ in range(10000):
        active_idx = torch.where(active)[0]
        if active_idx.numel() == 0:
            return points

        count = active_idx.numel()
        area_draw = (
            torch.rand(count, dtype=dtype, device=device, generator=generator)
            * cumulative_areas[active_idx, -1]
        )
        triangle_idx = torch.sum(
            area_draw.unsqueeze(-1) >= cumulative_areas[active_idx], dim=-1
        ).clamp_max(triangle_areas.shape[-1] - 1)
        vertex_1 = vertices[active_idx, triangle_idx]
        vertex_2 = vertices[active_idx, triangle_idx + 1]

        bary = torch.rand(count, 2, dtype=dtype, device=device, generator=generator)
        bary = torch.where((torch.sum(bary, dim=-1) > 1.0).unsqueeze(-1), 1.0 - bary, bary)
        samples = (
            site_xy[active_idx]
            + bary[:, :1] * (vertex_1 - site_xy[active_idx])
            + bary[:, 1:] * (vertex_2 - site_xy[active_idx])
        )

        ok = torch.linalg.norm(samples - site_xy[active_idx], dim=-1) >= min_distance[active_idx]
        accepted = active_idx[ok]
        points[accepted] = samples[ok]
        active[accepted] = False

    raise RuntimeError("Failed to drop UTs satisfying the minimum distance")


def _tr38901_virtual_bs_locations(
    ut_loc: Tensor,
    site_positions: Tensor,
    bs_height: float,
    wrap_vectors: Tensor,
) -> Tensor:
    """Per-UT wrapped BS locations `[batch_size, num_sites*3, num_ut, 3]` [m]."""
    batch_size, num_ut, _ = ut_loc.shape
    num_sites = site_positions.shape[0]
    site_images = site_positions.reshape(1, 1, num_sites, 1, 2) + wrap_vectors.reshape(1, 1, 1, -1, 2)
    distances = torch.linalg.norm(
        ut_loc[:, :, :2].reshape(batch_size, num_ut, 1, 1, 2) - site_images, dim=-1
    )
    best = torch.argmin(distances, dim=-1)
    site_idx = torch.arange(num_sites, device=ut_loc.device).reshape(1, 1, num_sites)
    selected_xy = site_images[0, 0, site_idx, best, :]
    z = torch.full((*selected_xy.shape[:-1], 1), bs_height, dtype=ut_loc.dtype, device=ut_loc.device)
    selected_sites = torch.cat([selected_xy, z], dim=-1)
    return selected_sites.repeat_interleave(3, dim=2).permute(0, 2, 1, 3)


def gen_tr38901_multicell_topology(
    scenario: str,
    batch_size: int,
    num_ut_per_sector: int,
    carrier_frequency: float,
    num_rings: int = 2,
    use_3gpp_calibration_defaults: bool = True,
    isd: float | None = None,
    bs_height: float | None = None,
    min_bs_ut_dist: float | None = None,
    indoor_probability: float | None = None,
    apply_tr36873_indoor_heights: bool | None = None,
    return_site_positions: bool = False,
    enforce_indoor_distance: bool = True,
    dtype: torch.dtype = torch.float32,
    device: Device = None,
    generator: torch.Generator | None = None,
) -> tuple:
    """Generate a TR 38.901 multi-cell calibration topology (Tables 7.8-1, 7.8-2, 7.2-3).

    Returns an 11-tuple ``(ut_loc, bs_loc, ut_orientations, bs_orientations,
    ut_velocities, in_state, None, bs_virtual_loc, bs_site_ids, None,
    distance_2d_in)``, or ``(topology, site_positions)`` if
    ``return_site_positions=True``.
    """
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("`batch_size` must be a positive integer")
    if not isinstance(num_ut_per_sector, int) or isinstance(num_ut_per_sector, bool) or num_ut_per_sector <= 0:
        raise ValueError("`num_ut_per_sector` must be a positive integer")
    if not isinstance(num_rings, int) or isinstance(num_rings, bool) or num_rings not in (0, 1, 2):
        raise ValueError("`num_rings` must be 0, 1, or 2")

    scenario_key = scenario.lower().replace("-calibration", "")
    if scenario_key not in ("umi", "uma", "rma"):
        raise ValueError("`scenario` must be one of 'umi', 'uma', or 'rma'")
    if carrier_frequency <= 0.0:
        raise ValueError("`carrier_frequency` must be positive")

    if use_3gpp_calibration_defaults:
        isd, bs_height, min_bs_ut_dist, indoor_probability = _tr38901_calibration_defaults(
            scenario_key, isd, bs_height, min_bs_ut_dist, indoor_probability
        )
    elif None in (isd, bs_height, min_bs_ut_dist, indoor_probability):
        raise ValueError(
            "`isd`, `bs_height`, `min_bs_ut_dist`, and `indoor_probability` must be provided "
            "when `use_3gpp_calibration_defaults` is False"
        )

    assert isd is not None and bs_height is not None and min_bs_ut_dist is not None and indoor_probability is not None
    if isd <= 0.0:
        raise ValueError("`isd` must be positive")
    if bs_height <= 0.0:
        raise ValueError("`bs_height` must be positive")
    if min_bs_ut_dist < 0.0:
        raise ValueError("`min_bs_ut_dist` must be non-negative")
    if not 0.0 <= indoor_probability <= 1.0:
        raise ValueError("`indoor_probability` must be between zero and one")
    if apply_tr36873_indoor_heights is None:
        apply_tr36873_indoor_heights = scenario_key in ("umi", "uma")
    elif not isinstance(apply_tr36873_indoor_heights, bool):
        raise TypeError("`apply_tr36873_indoor_heights` must be bool or None")
    if scenario_key == "rma" and apply_tr36873_indoor_heights:
        raise ValueError("RMa UT heights are fixed to 1.5 m by TR 38.901 Table 7.2-3")

    site_positions = _tr38901_site_positions(num_rings, isd, dtype, device)
    num_sites = site_positions.shape[0]
    num_ut = num_sites * 3 * num_ut_per_sector
    cell_radius = torch.tensor(isd / math.sqrt(3.0), dtype=dtype, device=device)
    min_distance = torch.tensor(min_bs_ut_dist, dtype=dtype, device=device)
    indoor_prob_t = torch.tensor(indoor_probability, dtype=dtype, device=device)

    sector_yaws = torch.deg2rad(torch.tensor([30.0, 150.0, 270.0], dtype=dtype, device=device))
    per_batch_site_xy = site_positions.repeat_interleave(3 * num_ut_per_sector, dim=0)
    per_batch_boresight = sector_yaws.repeat_interleave(num_ut_per_sector).repeat(num_sites)
    site_xy_flat = per_batch_site_xy.repeat(batch_size, 1)
    boresight_flat = per_batch_boresight.repeat(batch_size)
    total_ut = batch_size * num_ut

    in_state_flat = torch.rand(total_ut, dtype=dtype, device=device, generator=generator) < indoor_prob_t
    in_state = in_state_flat.reshape(batch_size, num_ut)

    max_indoor_distance = 10.0 if scenario_key == "rma" else 25.0
    legacy_link_specific = scenario_key in ("umi", "uma") and carrier_frequency < 6e9
    if legacy_link_specific:
        d2d_in_by_site = max_indoor_distance * torch.rand(
            batch_size, num_sites, num_ut, dtype=dtype, device=device, generator=generator
        )
        d2d_in_by_site = torch.where(in_state.unsqueeze(1), d2d_in_by_site, torch.zeros_like(d2d_in_by_site))
        home_site_ids = torch.arange(num_sites, dtype=torch.int64, device=device).repeat_interleave(
            3 * num_ut_per_sector
        )
        home_site_index = home_site_ids.reshape(1, 1, num_ut).expand(batch_size, 1, -1)
        home_d2d_in = torch.gather(d2d_in_by_site, dim=1, index=home_site_index).squeeze(1)
        distance_2d_in = d2d_in_by_site.repeat_interleave(3, dim=1)
    else:
        u1 = torch.rand(total_ut, dtype=dtype, device=device, generator=generator)
        u2 = torch.rand(total_ut, dtype=dtype, device=device, generator=generator)
        d2d_in_flat = max_indoor_distance * torch.minimum(u1, u2)
        d2d_in_flat = torch.where(in_state_flat, d2d_in_flat, torch.zeros_like(d2d_in_flat))
        home_d2d_in = d2d_in_flat.reshape(batch_size, num_ut)
        distance_2d_in = home_d2d_in

    if enforce_indoor_distance:
        effective_min_dist = min_distance + home_d2d_in.reshape(total_ut)
    else:
        effective_min_dist = torch.zeros_like(home_d2d_in).reshape(total_ut) + min_distance

    xy_flat = _tr38901_drop_sector_ut_batch(
        site_xy_flat, cell_radius, effective_min_dist, boresight_flat, generator
    )

    if apply_tr36873_indoor_heights:
        num_floors = torch.randint(4, 9, (total_ut,), dtype=torch.int64, device=device, generator=generator)
        floor = (
            torch.floor(
                torch.rand(total_ut, dtype=dtype, device=device, generator=generator) * num_floors.to(dtype)
            )
            + 1.0
        )
        indoor_height = 3.0 * (floor - 1.0) + 1.5
        height_flat = torch.where(in_state_flat, indoor_height, torch.full_like(indoor_height, 1.5))
    else:
        height_flat = torch.full((total_ut,), 1.5, dtype=dtype, device=device)

    ut_loc = torch.cat([xy_flat, height_flat.unsqueeze(-1)], dim=-1).reshape(batch_size, num_ut, 3)

    bs_site_loc = torch.cat(
        [site_positions, torch.full((num_sites, 1), bs_height, dtype=dtype, device=device)], dim=-1
    )
    bs_loc = bs_site_loc.repeat_interleave(3, dim=0).reshape(1, num_sites * 3, 3).expand(batch_size, -1, -1).clone()

    bs_yaw = sector_yaws.repeat(num_sites).reshape(1, num_sites * 3, 1).expand(batch_size, -1, -1)
    bs_orientations = torch.cat(
        [bs_yaw, torch.zeros(batch_size, num_sites * 3, 2, dtype=dtype, device=device)], dim=-1
    )

    ut_orientations = torch.zeros(batch_size, num_ut, 3, dtype=dtype, device=device)
    ut_velocities = torch.zeros(batch_size, num_ut, 3, dtype=dtype, device=device)

    wrap_vectors = _tr38901_wrap_vectors(num_rings, isd, dtype, device)
    bs_virtual_loc = _tr38901_virtual_bs_locations(ut_loc, site_positions, bs_height, wrap_vectors)
    bs_site_ids = torch.arange(num_sites, dtype=torch.int64, device=device).repeat_interleave(3)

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
        None,
        distance_2d_in,
    )
    if return_site_positions:
        return output, site_positions
    return output

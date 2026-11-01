"""Blockage of TR 38.901 Section 7.6.4: models A and B.

Follows `BlockageModelA` and `BlockageModelB` in Sionna 2.2.1's
`sionna/phy/channel/tr38901/blockage.py` (kind a, plain PyTorch). Both turn
arrival angles at the UT into a loss [dB] with the knife-edge diffraction of
Eqs. (7.6-23) and (7.6-30), and neither changes the LoS state of a link.

- Model A (Section 7.6.4.1) is stochastic: a few angular regions around each
  UT, drawn once per topology, plus an optional 30 dB self-blocking region
  from the user's body. It gives one loss per cluster, which the ray
  generator folds into the cluster powers.
- Model B (Section 7.6.4.2) is geometric: rectangular screens at given
  positions, each turned to face the incoming ray. It gives one loss per ray,
  applied as an amplitude in Step 11.

Unlike Sionna, a model is a small configuration object handed to the channel
(`UMa(..., blockage=BlockageModelA("portrait"))`); the scenario is passed in
when it is used. Blockage does not evolve over the time samples of one
channel realisation (the optional temporal variability is not implemented).
"""

import math

import torch
from torch import Tensor

from sionna_rs.phy.channel.tr38901.spatial_consistency import (
    spatial_consistency_correlation_matrix,
    spatial_consistency_matrix_sqrt,
)
from sionna_rs.phy.channel.utils import deg_2_rad, rad_2_deg, wrap_angle_0_360

__all__ = ["BlockageModelA", "BlockageModelB"]


def _signed_difference(angle: Tensor, reference: Tensor) -> Tensor:
    """`angle - reference` [deg], wrapped into `[-180, 180)`."""
    return torch.remainder(angle - reference + 180.0, 360.0) - 180.0


def _knife_edge(excess: Tensor, negative: Tensor, wavelength: float) -> Tensor:
    """One edge's term of Eqs. (7.6-23) and (7.6-30), from an excess path [m].

    `negative` marks the edges whose term counts negatively.
    """
    radicand = (math.pi / wavelength * excess).clamp_min(0.0)
    sign = 1.0 - 2.0 * negative.to(excess.dtype)
    return torch.atan(sign * 0.5 * math.pi * torch.sqrt(radicand)) / math.pi


def _loss_db(product: Tensor) -> Tensor:
    """`-20 log10(1 - (F1 + F2)(F3 + F4))` [dB], kept finite."""
    return -20.0 * torch.log10((1.0 - product).clamp_min(torch.finfo(product.dtype).eps))


# ---------------------------------------------------------------------------
# Model A: stochastic angular blocking regions


class BlockageModelA:
    """Blockage model A (Section 7.6.4.1), for UMi, UMa, RMa and InH.

    :param self_blocking: `"portrait"` or `"landscape"` (Table 7.6.4.1-1) for a
        compliant model; `"none"` leaves the user's body out, which the spec
        does not allow.
    :param num_non_self_blockers: number of blocking regions around each UT
        (4 in the spec).

    Each region is centred on the horizon (theta_k = 90 deg), at an azimuth
    phi_k that is uniform and spatially correlated across UTs (Section
    7.6.3.4), and is x_k wide and y_k high (Table 7.6.4.1-2). The correlation
    rho_u of the uniform centres is reached through a Gaussian copula with
    rho_g = 2 sin(pi rho_u / 6).
    """

    # (phi_sb, x_sb, theta_sb, y_sb) [deg], in the UT's local coordinates.
    _SELF_BLOCKING = {"portrait": (260.0, 120.0, 100.0, 80.0),
                      "landscape": (40.0, 160.0, 110.0, 75.0)}
    per_ray = False

    def __init__(self, self_blocking: str, num_non_self_blockers: int = 4):
        if self_blocking not in ("portrait", "landscape", "none"):
            raise ValueError("self_blocking must be 'portrait', 'landscape' or 'none', "
                             f"got {self_blocking!r}")
        if not isinstance(num_non_self_blockers, int) or num_non_self_blockers < 0:
            raise ValueError("num_non_self_blockers must be a non-negative int")
        self.self_blocking = self_blocking
        self.num_non_self_blockers = num_non_self_blockers
        # The blocking regions of the current topology, each [batch, num_ut, K] [deg],
        # and the UT-domain filter that correlated their centres.
        self.blocker_phi = self.blocker_x = self.blocker_y = None
        self.matrix_sqrt = None

    def topology_updated(self, scenario) -> None:
        """Draw the blocking regions around every UT of the new topology."""
        if scenario.KIND not in ("umi", "uma", "rma", "inh"):
            raise ValueError("blockage model A is specified for UMi, UMa, RMa and InH only; "
                             "use model B with explicit screens for InF")
        shape = (scenario.batch_size, scenario.num_ut, self.num_non_self_blockers)
        inh = scenario.KIND == "inh"
        rand = lambda: torch.rand(shape, dtype=scenario._dtype,  # noqa: E731
                                  device=scenario._device, generator=scenario._generator)
        self.blocker_phi = 360.0 * self._correlated_uniform(scenario, shape)
        if inh:
            self.blocker_x, self.blocker_y = 15.0 + 30.0 * rand(), 5.0 + 10.0 * rand()
        else:
            self.blocker_x = 5.0 + 10.0 * rand()
            self.blocker_y = torch.full_like(self.blocker_x, 5.0)

    def _correlated_uniform(self, scenario, shape) -> Tensor:
        """Uniform draws, correlated over UTs by distance (Table 7.6.4.1-4)."""
        # 10 m outdoors, 5 m for an O2I UT or anywhere in InH. Outdoor and O2I
        # UTs do not correlate with one another.
        if scenario.KIND == "inh":
            o2i = torch.zeros_like(scenario.indoor)
            corr_dist = torch.full(o2i.shape, 5.0, dtype=scenario._dtype, device=scenario._device)
        else:
            o2i = scenario.indoor & scenario.o2i_pathloss_enabled
            corr_dist = torch.where(o2i, scenario._real(5.0), scenario._real(10.0))
        states = o2i.to(torch.int64) + 2 * scenario.ut_spatial_region_ids
        rho_u = spatial_consistency_correlation_matrix(
            scenario.matrix_ut_distance_2d, corr_dist, states=states, per_terminal=True)
        rho_g = (2.0 * torch.sin(math.pi / 6.0 * rho_u)).clamp(-1.0, 1.0)
        self.matrix_sqrt = spatial_consistency_matrix_sqrt(rho_g)  # [batch, num_ut, num_ut]

        white = torch.randn(shape, dtype=scenario._dtype, device=scenario._device,
                            generator=scenario._generator)
        gauss = self.matrix_sqrt @ white
        eps = torch.finfo(scenario._dtype).eps
        return (0.5 * torch.erfc(-gauss / math.sqrt(2.0))).clamp(eps, 1.0 - eps)

    def __call__(self, scenario, aoa: Tensor, zoa: Tensor, los_aoa: Tensor,
                 los_zoa: Tensor) -> tuple[Tensor, Tensor]:
        """The loss [dB] of each cluster and of the LoS ray.

        :param aoa, zoa: cluster arrival angles [deg], `[batch, num_bs, num_ut, C]`.
        :param los_aoa, los_zoa: LoS arrival angles [deg], `[batch, num_bs, num_ut]`.
        """
        if self.blocker_phi is None:
            raise RuntimeError("topology_updated must run before the model is used")
        angles = (torch.cat([aoa, los_aoa.unsqueeze(-1)], dim=-1),
                  torch.cat([zoa, los_zoa.unsqueeze(-1)], dim=-1))
        loss = torch.zeros_like(angles[0])
        if self.num_non_self_blockers > 0:
            loss = loss + self._non_self_blocking_loss(scenario, *angles)
        if self.self_blocking != "none":
            loss = loss + self._self_blocking_loss(scenario, *angles)
        return loss[..., :-1], loss[..., -1]

    def _non_self_blocking_loss(self, scenario, aoa: Tensor, zoa: Tensor) -> Tensor:
        """Eqs. (7.6-22) to (7.6-27), summed over the regions."""
        # Regions [batch, 1, num_ut, 1, K] against angles [batch, bs, ut, n, 1].
        phi_k, x_k, y_k = (v.unsqueeze(1).unsqueeze(3)
                           for v in (self.blocker_phi, self.blocker_x, self.blocker_y))
        r = 2.0 if scenario.KIND == "inh" else 10.0  # Distance to the blocker [m].
        phi = _signed_difference(aoa.unsqueeze(-1), phi_k)
        theta = zoa.unsqueeze(-1) - 90.0
        inside = (phi.abs() < x_k) & (theta.abs() < y_k)

        def edge(delta: Tensor, flip: Tensor) -> Tensor:
            # The excess path past an edge at angle delta, for a blocker r away.
            cos = torch.cos(deg_2_rad(delta)).clamp_min(torch.finfo(delta.dtype).eps)
            return _knife_edge(r * (1.0 / cos - 1.0), flip, scenario.wavelength)

        # Table 7.6.4.1-3: an edge's term changes sign once the ray is past it.
        f_a = edge(phi - 0.5 * x_k, phi > 0.5 * x_k) + edge(phi + 0.5 * x_k, phi < -0.5 * x_k)
        f_z = (edge(theta - 0.5 * y_k, theta > 0.5 * y_k)
               + edge(theta + 0.5 * y_k, theta < -0.5 * y_k))
        loss = torch.where(inside, _loss_db(f_a * f_z), torch.zeros_like(phi))
        return loss.sum(dim=-1)

    def _self_blocking_loss(self, scenario, aoa: Tensor, zoa: Tensor) -> Tensor:
        """30 dB inside the self-blocking region of Table 7.6.4.1-1.

        The region is fixed to the UT, so the arrival angles are first turned
        into the UT's local coordinates (Eqs. 7.1-7 and 7.1-8).
        """
        phi_sb, x_sb, theta_sb, y_sb = self._SELF_BLOCKING[self.self_blocking]
        theta, phi = deg_2_rad(zoa), deg_2_rad(aoa)
        direction = torch.stack([torch.sin(theta) * torch.cos(phi),
                                 torch.sin(theta) * torch.sin(phi), torch.cos(theta)], dim=-1)
        # R^T rotates GCS into LCS; one rotation per UT, [batch, 1, ut, 1, 3, 3].
        rotation = _rotation_matrix(scenario.ut_orientations)[:, None, :, None]
        local = (rotation.transpose(-1, -2) @ direction.unsqueeze(-1)).squeeze(-1)
        theta_local = rad_2_deg(torch.acos(local[..., 2].clamp(-1.0, 1.0)))
        phi_local = wrap_angle_0_360(rad_2_deg(torch.atan2(local[..., 1], local[..., 0])))
        blocked = ((_signed_difference(phi_local, phi_sb).abs() < 0.5 * x_sb)
                   & ((theta_local - theta_sb).abs() < 0.5 * y_sb))
        return 30.0 * blocked.to(aoa.dtype)


def _rotation_matrix(orientations: Tensor) -> Tensor:
    """The rotation R of Eq. (7.1-4) for orientations (alpha, beta, gamma) [rad]."""
    a, b, c = orientations.unbind(-1)
    ca, sa, cb, sb, cc, sc = a.cos(), a.sin(), b.cos(), b.sin(), c.cos(), c.sin()
    return torch.stack([
        torch.stack([ca * cb, ca * sb * sc - sa * cc, ca * sb * cc + sa * sc], dim=-1),
        torch.stack([sa * cb, sa * sb * sc + ca * cc, sa * sb * cc - ca * sc], dim=-1),
        torch.stack([-sb, cb * sc, cb * cc], dim=-1),
    ], dim=-2)


# ---------------------------------------------------------------------------
# Model B: geometric screens


class BlockageModelB:
    """Blockage model B (Section 7.6.4.2): rectangular screens.

    :param centers: screen centres [m], `[K, 3]` or `[batch, K, 3]`.
    :param widths, heights: screen sizes [m], `[K]` or `[batch, K]`. Table
        7.6.4.2-5 suggests sizes for people, vehicles and robots.

    For each ray the screen turns about its centre to face the ray. Its loss
    is then the product of two knife-edge pairs, one seen from above (width)
    and one from the side (height); losses of several screens add in dB.
    """

    per_ray = True

    def __init__(self, centers, widths, heights):
        centers, widths, heights = (torch.as_tensor(v, dtype=torch.float64)
                                    for v in (centers, widths, heights))
        if centers.dim() == 2:
            centers = centers.unsqueeze(0)
        widths = widths.unsqueeze(0) if widths.dim() == 1 else widths
        heights = heights.unsqueeze(0) if heights.dim() == 1 else heights
        if centers.dim() != 3 or centers.shape[-1] != 3:
            raise ValueError("centers must have shape [K, 3] or [batch, K, 3]")
        if widths.dim() != 2 or heights.dim() != 2:
            raise ValueError("widths and heights must have shape [K] or [batch, K]")
        if widths.shape[-1] != centers.shape[-2] or heights.shape[-1] != centers.shape[-2]:
            raise ValueError("widths and heights must have one entry per screen")
        if not bool(((widths > 0.0) & (heights > 0.0)).all()):
            raise ValueError("screen widths and heights must be positive")
        self.centers, self.widths, self.heights = centers, widths, heights

    @property
    def num_blockers(self) -> int:
        return self.centers.shape[-2]

    def topology_updated(self, scenario) -> None:
        """Nothing to draw: the screens are given."""

    def __call__(self, scenario, aoa: Tensor, zoa: Tensor, los_aoa: Tensor,
                 los_zoa: Tensor) -> tuple[Tensor, Tensor]:
        """The loss [dB] of each ray and of the LoS ray.

        :param aoa, zoa: ray arrival angles [deg], `[batch, num_bs, num_ut, C, R]`.
        :param los_aoa, los_zoa: LoS arrival angles [deg], `[batch, num_bs, num_ut]`.
        """
        ray_loss = self._screen_loss(scenario, aoa, zoa, direct_path=False)
        los_loss = self._screen_loss(scenario, los_aoa[..., None, None], los_zoa[..., None, None],
                                     direct_path=True)
        return ray_loss, los_loss[..., 0, 0]

    def _screen_loss(self, scenario, aoa: Tensor, zoa: Tensor, direct_path: bool) -> Tensor:
        """The loss [dB] of every ray, summed over the screens."""
        batch_size = scenario.batch_size
        as_real = lambda v: v.to(scenario._dtype).to(scenario._device)  # noqa: E731
        centers, widths, heights = (as_real(v).expand(batch_size, *v.shape[1:])
                                    for v in (self.centers, self.widths, self.heights))
        theta, phi = deg_2_rad(zoa), deg_2_rad(aoa)
        # The arrival direction, pointing from the UT back along the ray: [..., 1, 3].
        ray = torch.stack([torch.sin(theta) * torch.cos(phi), torch.sin(theta) * torch.sin(phi),
                           torch.cos(theta)], dim=-1).unsqueeze(-2)
        # Everything broadcasts to [batch, bs, ut, C, R, K].
        rx = scenario.ut_loc[:, None, :, None, None, None, :]
        tx = scenario.bs_virtual_loc[:, :, :, None, None, None, :]
        centers = centers[:, None, None, None, None]
        widths, heights = widths[:, None, None, None, None], heights[:, None, None, None, None]

        wavelength = scenario.wavelength
        f_w, active_w = self._edge_pair(ray, rx, tx, centers, widths, direct_path, "top",
                                        wavelength)
        f_h, active_h = self._edge_pair(ray, rx, tx, centers, heights, direct_path, "side",
                                        wavelength)
        loss = torch.where(active_w & active_h, _loss_db(f_w * f_h), torch.zeros_like(f_w))
        return loss.sum(dim=-1)

    @staticmethod
    def _edge_pair(ray: Tensor, rx: Tensor, tx: Tensor, centers: Tensor, size: Tensor,
                   direct_path: bool, view: str, wavelength: float) -> tuple[Tensor, Tensor]:
        """The two knife-edge terms of one screen dimension, Eq. (7.6-30).

        The screen and the TX are written in a 2D frame from the UT: `along`
        the ray and `across` it. Seen from above (`"top"`) the frame is
        horizontal and the width matters; seen from the `"side"` it is the
        vertical plane through the ray and the height matters.
        """
        eps = torch.finfo(ray.dtype).eps
        horizontal = torch.linalg.norm(ray[..., :2], dim=-1).clamp_min(eps)
        heading = ray[..., :2] / horizontal.unsqueeze(-1)

        def frame(point: Tensor) -> tuple[Tensor, Tensor]:
            rel = point - rx
            ahead = (rel[..., :2] * heading).sum(dim=-1)
            if view == "top":
                across = rel[..., 1] * heading[..., 0] - rel[..., 0] * heading[..., 1]
                return ahead, across
            up = rel[..., 2]
            return (ahead * horizontal + up * ray[..., 2],
                    -ahead * ray[..., 2] + up * horizontal)

        along, across = frame(centers)
        edge_1, edge_2 = across - 0.5 * size, across + 0.5 * size
        d1_1 = torch.sqrt(along**2 + edge_1**2)
        d1_2 = torch.sqrt(along**2 + edge_2**2)
        if direct_path:
            # The LoS ray ends at the TX, so the path bends around each edge.
            tx_along, tx_across = frame(tx)
            length = torch.sqrt(tx_along**2 + tx_across**2)
            d2_1 = torch.sqrt((tx_along - along) ** 2 + (tx_across - edge_1) ** 2)
            d2_2 = torch.sqrt((tx_along - along) ** 2 + (tx_across - edge_2) ** 2)
            excess_1, excess_2 = d1_1 + d2_1 - length, d1_2 + d2_2 - length
            metric_1, metric_2 = d1_1 + d2_1, d1_2 + d2_2
            active = (along > 0.0) & (along < length.clamp_min(eps))
        else:
            # A cluster ray comes from far away: plane-wave excess path.
            excess_1, excess_2 = d1_1 - along, d1_2 - along
            metric_1, metric_2 = d1_1, d1_2
            active = along > 0.0
        # An edge counts positive if the ray passes through the screen or the
        # edge is the far one; the near edge of a screen beside the ray, negative.
        hits = across.abs() <= 0.5 * size
        f_1 = _knife_edge(excess_1, ~(hits | (metric_1 > metric_2)), wavelength)
        f_2 = _knife_edge(excess_2, ~(hits | (metric_2 > metric_1)), wavelength)
        return f_1 + f_2, active

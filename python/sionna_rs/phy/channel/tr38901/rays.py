"""Clusters and rays, Steps 5 to 9 of TR 38.901 Section 7.5.

Follows `RaysGenerator` in Sionna 2.2.1's `sionna/phy/channel/tr38901/rays.py`
(kind a, plain PyTorch). Given the LSPs of a link it draws the cluster delays
and powers, spreads each cluster into `rays_per_cluster` rays around its mean
angles, couples the rays at random within the cluster, and draws their
cross-polarisation ratios. The result is the `Rays` that
`ChannelCoefficientsGenerator` turns into channel coefficients.

With `spatial_consistency`, every cluster- and ray-specific draw comes from a
spatially correlated field instead of an independent one (Sections 7.6.3.1 and
7.6.3.4). The fields belong to one topology snapshot and are not kept across
updates.

With a `blockage` model (Section 7.6.4, `blockage.py`) the arrival angles at
the UT are turned into losses after Step 8: model A's cluster losses scale the
cluster powers, model B's ray losses go to Step 11 with the rays. The two
clusters Step 11 splits are chosen before blockage weakens them.
"""

import math

import torch
from torch import Tensor, nn

from sionna_rs.phy.channel.tr38901.channel_coefficients import Rays
from sionna_rs.phy.channel.tr38901.lsp import LSP
from sionna_rs.phy.channel.tr38901.spatial_consistency import LinkFields
from sionna_rs.phy.channel.utils import deg_2_rad, wrap_angle_0_360

__all__ = ["RaysGenerator"]

# The ray offsets within a cluster, in units of the cluster spread (Table 7.5-3).
_RAY_OFFSETS = (
    0.0447, -0.0447, 0.1413, -0.1413, 0.2492, -0.2492, 0.3715, -0.3715,
    0.5129, -0.5129, 0.6797, -0.6797, 0.8844, -0.8844, 1.1481, -1.1481,
    1.5195, -1.5195, 2.1551, -2.1551,
)
# The three sub-clusters the two strongest clusters split into (Section 7.5, Step 11).
_SUBCLUSTERS = ((0, 1, 2, 3, 4, 5, 6, 7, 18, 19), (8, 9, 10, 11, 16, 17), (12, 13, 14, 15))
# Correlation distances of the cluster and ray draws, as (LoS, NLoS, O2I) [m]
# (Table 7.6.3.1-2).
_CORR_DISTANCES = {
    "uma": (40.0, 50.0, 15.0), "umi": (12.0, 15.0, 15.0), "rma": (50.0, 60.0, 15.0),
    "inh": (10.0, 10.0, 10.0), "inf": (10.0, 10.0, 10.0),
}


class RaysGenerator(nn.Module):
    """Draws clusters and rays for the current topology of `scenario`.

    `topology_updated()` must run after every change to the scenario, since it
    recomputes the cluster mask and the spatial correlation factors.
    `spatial_consistency` defaults to the scenario's own setting; `blockage`
    is a `BlockageModelA`, a `BlockageModelB` or `None`.
    """

    def __init__(self, scenario, spatial_consistency: bool | None = None, blockage=None):
        super().__init__()
        self._scenario = scenario
        self.blockage = blockage
        self._dtype = scenario._dtype
        self._device = scenario._device
        self._spatial_consistency = (scenario.spatial_consistency_enabled
                                     if spatial_consistency is None
                                     else bool(spatial_consistency))
        if self._spatial_consistency and scenario.KIND not in _CORR_DISTANCES:
            raise ValueError(f"no ray correlation distances for scenario {scenario.KIND!r}")
        self._fields = LinkFields(scenario, self._spatial_consistency,
                                  _CORR_DISTANCES.get(scenario.KIND))
        self.register_buffer("_ray_offsets",
                             torch.tensor(_RAY_OFFSETS[: scenario.rays_per_cluster],
                                          dtype=self._dtype, device=self._device),
                             persistent=False)
        self._subclusters = [torch.tensor(group, dtype=torch.int64, device=self._device)
                             for group in _SUBCLUSTERS]

    @property
    def spatial_consistency_enabled(self) -> bool:
        return self._spatial_consistency

    def topology_updated(self) -> None:
        """Recompute the cluster mask and correlation factors after a change."""
        self._cluster_mask = self._compute_cluster_mask()
        self._fields.topology_updated()
        if self.blockage is not None:
            self.blockage.topology_updated(self._scenario)

    def forward(self, lsp: LSP) -> Rays:
        """The clusters and rays of every link, from one LSP realisation."""
        delays, unscaled_delays, order = self._cluster_delays(lsp.ds, lsp.k_factor)
        powers, angle_powers = self._cluster_powers(lsp.ds, lsp.k_factor,
                                                    unscaled_delays, order)
        aoa, cluster_aoa = self._azimuth_angles(lsp.asa, lsp.k_factor, angle_powers, "aoa",
                                                order)
        aod, _ = self._azimuth_angles(lsp.asd, lsp.k_factor, angle_powers, "aod", order)
        zoa, cluster_zoa = self._zenith_angles(lsp.zsa, lsp.k_factor, angle_powers, "zoa",
                                               order)
        zod, _ = self._zenith_angles(lsp.zsd, lsp.k_factor, angle_powers, "zod", order)
        xpr = self._cross_polarization_power_ratios(order)

        strongest = torch.topk(powers, k=min(2, powers.shape[-1]), dim=-1).indices
        aoa, aod, zoa, zod = (self._shuffle_angles(angles, strongest, order)
                              for angles in (aoa, aod, zoa, zod))

        # Blockage, at the UT end (the arrival end in this downlink view).
        s = self._scenario
        ray_loss = los_loss = None
        in_powers = False
        if self.blockage is not None and self.blockage.per_ray:
            ray_loss, los_loss = self.blockage(s, aoa, zoa, s.los_aoa, s.los_zoa)
        elif self.blockage is not None:
            cluster_loss, los_loss = self.blockage(s, cluster_aoa, cluster_zoa,
                                                   s.los_aoa, s.los_zoa)
            powers = powers * torch.pow(10.0, -cluster_loss / 10.0)
            ray_loss = cluster_loss.unsqueeze(-1).expand_as(aoa)
            in_powers = True

        # The phases of Step 10 come from the coefficient generator unless the
        # fields have to be spatially consistent.
        phases = self._random_initial_phases(order) if self._spatial_consistency else None
        return Rays(delays=delays, powers=powers, aoa=deg_2_rad(aoa), aod=deg_2_rad(aod),
                    zoa=deg_2_rad(zoa), zod=deg_2_rad(zod), xpr=xpr, phases=phases,
                    strongest_clusters=strongest, blockage_loss_db=ray_loss,
                    blockage_in_powers=in_powers, los_blockage_loss_db=los_loss)

    # ------------------------------------------------------------- the steps

    def _compute_cluster_mask(self) -> Tensor:
        """`1` where a link has no cluster at that index, `[b, bs, ut, clusters]`.

        A link's number of clusters depends on its state, but the tensors are
        rectangular, so the unused tail is masked out instead.
        """
        s = self._scenario
        num_max = s.num_clusters_max
        mask = torch.zeros((s.batch_size, s.num_bs, s.num_ut, num_max),
                           dtype=self._dtype, device=self._device)
        indoor = s.indoor.unsqueeze(1)
        nlos = ~s.los & ~indoor if s.use_indoor_lsp_params else ~s.los
        states = [(s.los, s.num_clusters_los), (nlos, s.num_clusters_nlos)]
        if s.use_indoor_lsp_params:
            states.append((indoor, s.num_clusters_indoor))
        for selected, num_clusters in states:
            tail = torch.arange(num_max, device=self._device) >= num_clusters
            mask = mask + selected.unsqueeze(3).to(self._dtype) * tail.to(self._dtype)
        return mask

    def _cluster_delays(self, delay_spread: Tensor,
                        k_factor: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Step 5: exponentially distributed cluster delays, sorted.

        Returns the delays, the unscaled delays that Step 6 needs for the
        powers, and the permutation that sorted them.
        """
        s = self._scenario
        shape = (s.batch_size, s.num_bs, s.num_ut, s.num_clusters_max)
        r_tau = s.get_param("rTau").unsqueeze(3)
        # Keep the draw away from zero, where the logarithm blows up.
        x = self._fields.uniform(shape) * (1.0 - 1e-6) + 1e-6

        delays = -r_tau * delay_spread.unsqueeze(3) * torch.log(x)
        # Push a cluster the link does not have out to one second.
        delays = delays * (1.0 - self._cluster_mask) + self._cluster_mask
        delays = delays - delays.min(dim=3, keepdim=True).values
        order = torch.argsort(delays, dim=3)
        unscaled = torch.gather(delays, dim=3, index=order)

        # A LoS link's delays are compressed, since its first cluster is strong.
        k_db = 10.0 * torch.log10(k_factor)
        scaling = (0.7705 - 0.0433 * k_db + 0.0002 * k_db**2 + 0.000017 * k_db**3)
        return (torch.where(s.los.unsqueeze(3), unscaled / scaling.unsqueeze(3), unscaled),
                unscaled, order)

    def _cluster_powers(self, delay_spread: Tensor, k_factor: Tensor,
                        unscaled_delays: Tensor, order: Tensor) -> tuple[Tensor, Tensor]:
        """Step 6: cluster powers, normalised to one.

        Returns the powers, and the powers with the LoS specular component
        folded in, which Step 7 uses to spread the angles.
        """
        s = self._scenario
        shape = (s.batch_size, s.num_bs, s.num_ut, s.num_clusters_max)
        r_tau = s.get_param("rTau").unsqueeze(3)
        shadowing_db = s.get_param("zeta").unsqueeze(3)
        ds = delay_spread.unsqueeze(3)

        z = self._sort_by_delay(self._fields.normal(shape), order) * shadowing_db
        powers = (torch.exp(-unscaled_delays * (r_tau - 1.0) / (r_tau * ds))
                  * torch.pow(self._real(10.0), -z / 10.0))
        powers = powers * (1.0 - self._cluster_mask)
        powers = powers / powers.sum(dim=3, keepdim=True)

        # Drop the clusters more than 25 dB below the strongest one. The
        # threshold is taken before the specular component is added.
        threshold = powers.max(dim=3, keepdim=True).values * 10.0**-2.5
        powers = powers * ((powers >= threshold) & (self._cluster_mask == 0.0)).to(self._dtype)

        k = k_factor.unsqueeze(3)
        diffuse_scaling = 1.0 / (k + 1.0)
        with_los = torch.cat([diffuse_scaling * powers[..., :1] + k * diffuse_scaling,
                              diffuse_scaling * powers[..., 1:]], dim=3)
        return powers, torch.where(s.los.unsqueeze(3), with_los, powers)

    def _azimuth_angles(self, spread: Tensor, k_factor: Tensor, powers: Tensor,
                        kind: str, order: Tensor) -> tuple[Tensor, Tensor]:
        """Step 7: wrapped Gaussian azimuth angles [deg].

        Returns the ray angles `[b, bs, ut, c, rays]` and the cluster angles
        `[b, bs, ut, c]`, both in `(-180, 180]`.
        """
        s = self._scenario
        spread = spread.unsqueeze(3)
        if kind == "aod":
            angles_los, cluster_spread = s.los_aod, s.get_param("cASD")
        else:
            angles_los, cluster_spread = s.los_aoa, s.get_param("cASA")

        # C-phi maps the angle spread onto the inverse Gaussian below.
        k_db = (10.0 * torch.log10(k_factor)).unsqueeze(3)
        c_phi_nlos = s.get_param("CPhiNLoS").unsqueeze(3)
        c_phi_los = c_phi_nlos * (1.1035 - 0.028 * k_db - 0.002 * k_db**2 + 0.0001 * k_db**3)
        c_phi = torch.where(s.los.unsqueeze(3), c_phi_los, c_phi_nlos)

        z = (powers / powers.max(dim=3, keepdim=True).values).clamp(1e-6, 1.0)
        angles_prime = (2.0 * spread / 1.4) * (torch.sqrt(-torch.log(z)) / c_phi)

        sign, offset = self._cluster_perturbation(spread, order)
        angles = sign * angles_prime + offset + angles_los.unsqueeze(3)
        # A LoS link puts its first cluster exactly on the LoS direction.
        angles = angles - torch.where(
            s.los.unsqueeze(3),
            sign[..., :1] * angles_prime[..., :1] + offset[..., :1],
            torch.zeros_like(angles_prime[..., :1]),
        )
        rays = angles.unsqueeze(4) + cluster_spread.unsqueeze(3).unsqueeze(4) * self._ray_offsets
        return self._wrap_180(rays), self._wrap_180(angles)

    def _zenith_angles(self, spread: Tensor, k_factor: Tensor, powers: Tensor,
                       kind: str, order: Tensor) -> tuple[Tensor, Tensor]:
        """Step 7: Laplacian zenith angles [deg].

        Returns the ray angles `[b, bs, ut, c, rays]` and the cluster angles
        `[b, bs, ut, c]`, both in `[0, 180]`.
        """
        s = self._scenario
        indoor = s.indoor.unsqueeze(1)
        o2i = indoor if s.indoor_links_use_o2i_zenith_model else torch.zeros_like(indoor)
        los_links = (s.los & ~o2i).unsqueeze(3)
        nlos_links = (~s.los & ~o2i).unsqueeze(3)
        spread = spread.unsqueeze(3)

        if kind == "zod":
            angles_los = s.los_zod
            # The ZoD cluster spread follows the ZSD mean rather than a table entry.
            cluster_spread = (3.0 / 8.0) * torch.pow(self._real(10.0),
                                                     s.lsp_log_mean[..., 6])
        else:
            angles_los, cluster_spread = s.los_zoa, s.get_param("cZSA")

        k_db = (10.0 * torch.log10(k_factor)).unsqueeze(3)
        c_theta_nlos = s.get_param("CThetaNLoS").unsqueeze(3)
        c_theta_los = c_theta_nlos * (1.3086 + 0.0339 * k_db - 0.0077 * k_db**2
                                      + 0.0002 * k_db**3)
        c_theta = torch.where(los_links, c_theta_los, c_theta_nlos)

        z = (powers / powers.max(dim=3, keepdim=True).values).clamp(1e-6, 1.0)
        angles_prime = -spread * torch.log(z) / c_theta

        sign, offset = self._cluster_perturbation(spread, order)
        angles = sign * angles_prime + offset
        angles_los = angles_los.unsqueeze(3)
        # On a LoS link the first cluster lands on the LoS direction; otherwise
        # the clusters centre on the LoS zenith, offset for ZoD, or on the
        # horizon for an O2I link.
        on_los = -(sign[..., :1] * angles_prime[..., :1] + offset[..., :1] - angles_los)
        if kind == "zod":
            centre = torch.where(los_links, on_los, angles_los + s.zod_offset.unsqueeze(3))
        else:
            centre = torch.where(los_links, on_los, torch.zeros_like(on_los))
            centre = torch.where(nlos_links, angles_los, centre)
            centre = torch.where(o2i.unsqueeze(3), self._real(90.0), centre)
        angles = angles + centre

        rays = (angles.unsqueeze(4)
                + cluster_spread.unsqueeze(3).unsqueeze(4) * self._ray_offsets)
        return self._fold_180(rays), self._fold_180(angles)

    def _cluster_perturbation(self, spread: Tensor, order: Tensor) -> tuple[Tensor, Tensor]:
        """The random sign and offset each cluster angle gets in Step 7."""
        s = self._scenario
        shape = (s.batch_size, s.num_bs, s.num_ut, s.num_clusters_max)
        sign = self._sort_by_delay(self._fields.binary_sign(shape), order)
        offset = self._sort_by_delay(self._fields.normal(shape), order) * spread / 7.0
        return sign, offset

    def _shuffle_angles(self, angles: Tensor, strongest: Tensor, order: Tensor) -> Tensor:
        """Step 8: couple the rays of each cluster at random.

        The two strongest clusters are split into sub-clusters in Step 11, so
        their rays are only permuted inside their own sub-cluster.
        """
        s = self._scenario
        shape = (s.batch_size, s.num_bs, s.num_ut, s.num_clusters_max, s.rays_per_cluster)
        draws = self._sort_by_delay(self._fields.normal(shape, use_sign_field=True), order)
        indices = torch.argsort(draws, dim=-1)

        grouped = torch.arange(s.rays_per_cluster, dtype=torch.int64, device=self._device)
        grouped = grouped.expand(shape).clone()
        for group in self._subclusters:
            within = torch.argsort(draws.index_select(-1, group), dim=-1)
            grouped[..., group] = group[within]
        is_strongest = torch.zeros(shape[:-1], dtype=torch.bool, device=self._device)
        is_strongest = is_strongest.scatter(-1, strongest, True)
        indices = torch.where(is_strongest.unsqueeze(-1), grouped, indices)
        return torch.gather(angles, dim=4, index=indices)

    def _cross_polarization_power_ratios(self, order: Tensor) -> Tensor:
        """Step 9: log-normal cross-polarisation power ratios, one per ray."""
        s = self._scenario
        shape = (s.batch_size, s.num_bs, s.num_ut, s.num_clusters_max, s.rays_per_cluster)
        mu = s.get_param("muXPR").unsqueeze(3).unsqueeze(4)
        sigma = s.get_param("sigmaXPR").unsqueeze(3).unsqueeze(4)
        x = self._sort_by_delay(self._fields.normal(shape) * sigma + mu, order)
        return torch.pow(self._real(10.0), x / 10.0)

    def _random_initial_phases(self, order: Tensor) -> Tensor:
        """The four initial phases [rad] of each ray, for Step 10."""
        s = self._scenario
        shape = (s.batch_size, s.num_bs, s.num_ut, s.num_clusters_max,
                 s.rays_per_cluster, 4)
        phases = self._sort_by_delay(self._fields.uniform(shape), order)
        return phases * 2.0 * math.pi - math.pi

    # ------------------------------------------------------------- utilities

    def _sort_by_delay(self, samples: Tensor, order: Tensor) -> Tensor:
        """Reorder cluster-indexed draws the way the delays were sorted."""
        index = order
        while index.dim() < samples.dim():
            index = index.unsqueeze(-1)
        return torch.gather(samples, dim=3, index=index.expand_as(samples))

    def _wrap_180(self, angles: Tensor) -> Tensor:
        """Wrap azimuth angles into `(-180, 180]`."""
        angles = wrap_angle_0_360(angles)
        return torch.where(angles > 180.0, angles - 360.0, angles)

    def _fold_180(self, angles: Tensor) -> Tensor:
        """Fold zenith angles into `[0, 180]`, which reflects past the poles."""
        angles = wrap_angle_0_360(angles)
        return torch.where(angles > 180.0, 360.0 - angles, angles)

    def _real(self, value) -> Tensor:
        return torch.as_tensor(value, dtype=self._dtype, device=self._device)

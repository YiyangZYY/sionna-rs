"""Large-scale parameters and path loss, Steps 1 to 4 of TR 38.901 Section 7.5.

Follows `LSP` and `LSPGenerator` in Sionna 2.2.1's
`sionna/phy/channel/tr38901/lsp.py` (kind a, plain PyTorch). The seven LSPs are
log-normal, so they are drawn in the log domain, correlated there both across
LSPs of one link (Step 4) and across UTs by distance (WINNER II 3.3.1), then
mapped back. Path loss follows Section 7.4.1 with the O2I penetration of
Section 7.4.3, and the car penetration loss of Section 7.4.3.2 for RMa UTs
that sit in a car.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn

from sionna_rs.phy.channel.tr38901.spatial_consistency import (
    spatial_consistency_correlation_matrix,
    spatial_consistency_matrix_sqrt,
)

__all__ = ["LSP", "LSPGenerator"]

# The LSPs in the order this project stores them.
_LSP_NAMES = ("ds", "asd", "asa", "sf", "k_factor", "zsa", "zsd")
# Step 4 prescribes the Cholesky factor in the order [SF, K, DS, ASD, ASA, ZSD, ZSA].
_TO_STANDARD = (3, 4, 0, 1, 2, 6, 5)
_FROM_STANDARD = (2, 3, 4, 0, 1, 6, 5)
# Table 7.5-6 cross-correlations, as (parameter, row, column) in internal order.
_CROSS_CORRELATIONS = (
    ("corrASDvsDS", 0, 1), ("corrASAvsDS", 0, 2), ("corrASAvsSF", 3, 2),
    ("corrASDvsSF", 3, 1), ("corrDSvsSF", 3, 0), ("corrASDvsASA", 1, 2),
    ("corrASDvsK", 1, 4), ("corrASAvsK", 2, 4), ("corrDSvsK", 0, 4),
    ("corrSFvsK", 3, 4), ("corrZSDvsSF", 3, 6), ("corrZSAvsSF", 3, 5),
    ("corrZSDvsK", 6, 4), ("corrZSAvsK", 5, 4), ("corrZSDvsDS", 6, 0),
    ("corrZSAvsDS", 5, 0), ("corrZSDvsASD", 6, 1), ("corrZSAvsASD", 5, 1),
    ("corrZSDvsASA", 6, 2), ("corrZSAvsASA", 5, 2), ("corrZSDvsZSA", 5, 6),
)
# The per-LSP spatial correlation distances, in internal order.
_CORR_DIST_PARAMS = ("corrDistDS", "corrDistASD", "corrDistASA", "corrDistSF",
                     "corrDistK", "corrDistZSA", "corrDistZSD")
# Angle spreads are capped at these values (Section 7.5, Step 4).
_MAX_SPREAD = {"asd": 104.0, "asa": 104.0, "zsa": 52.0, "zsd": 52.0}


@dataclass
class LSP:
    """One realisation of the large-scale parameters, each `[batch, num_bs, num_ut]`.

    `ds` is the RMS delay spread [s], `asd`, `asa`, `zsa` and `zsd` the angle
    spreads [deg], `sf` the shadow fading and `k_factor` the Rician K-factor
    (used on LoS links only). `pathloss` is in dB, or `None` when the scenario
    has path loss switched off.
    """

    ds: Tensor
    asd: Tensor
    asa: Tensor
    sf: Tensor
    k_factor: Tensor
    zsa: Tensor
    zsd: Tensor
    pathloss: Tensor | None = None


class LSPGenerator(nn.Module):
    """Draws LSPs and path loss for the current topology of `scenario`.

    `topology_updated()` must run after every change to the scenario, since it
    recomputes the correlation factors the draw uses. Each call draws a fresh
    field; nothing is kept across topology updates.
    """

    def __init__(self, scenario):
        super().__init__()
        self._scenario = scenario
        self._dtype = scenario._dtype
        self._device = scenario._device
        self._generator = scenario._generator
        # UMi and UMa below 6 GHz keep the fixed 20 dB wall of Table 7.4.3-3.
        self._legacy_o2i = scenario._legacy_o2i
        self.register_buffer("_to_standard",
                             torch.tensor(_TO_STANDARD, dtype=torch.int64, device=self._device),
                             persistent=False)
        self.register_buffer("_from_standard",
                             torch.tensor(_FROM_STANDARD, dtype=torch.int64, device=self._device),
                             persistent=False)

    def topology_updated(self) -> None:
        """Recompute the correlation factors after a topology change."""
        self._cross_lsp_sqrt = self._cross_lsp_correlation_sqrt()
        self._spatial_lsp_sqrt = self._spatial_lsp_correlation_sqrt()
        self._o2i_penetration_sqrt = self._o2i_penetration_correlation_sqrt()

    def forward(self) -> LSP:
        """One realisation of the LSPs, and the path loss drawn with them."""
        s = self._scenario
        white = self._randn((s.batch_size, s.num_bs, s.num_ut, 7))

        # First correlate each LSP over the UTs, one independent field per LSP,
        # then correlate the seven LSPs of each link with one another.
        field = white.permute(0, 1, 3, 2).unsqueeze(3)
        field = (field @ self._spatial_lsp_sqrt.transpose(-1, -2)).squeeze(3)
        field = field.permute(0, 1, 3, 2)
        field = field.index_select(-1, self._to_standard).unsqueeze(-1)
        field = (self._cross_lsp_sqrt @ field).squeeze(-1)
        field = field.index_select(-1, self._from_standard)

        log_lsp = s.lsp_log_std * field + s.lsp_log_mean
        lsp = torch.pow(self._real(10.0), s.share_by_bs_site(log_lsp))

        values = {}
        for index, name in enumerate(_LSP_NAMES):
            value = lsp[..., index]
            if name in _MAX_SPREAD:
                value = torch.clamp(value, max=_MAX_SPREAD[name])
            values[name] = value
        pathloss = self.pathloss() if s.pathloss_enabled else None
        return LSP(**values, pathloss=pathloss)

    def pathloss(self) -> Tensor:
        """Total path loss [dB] of each link: basic, O2I and car penetration."""
        s = self._scenario
        pl = s.basic_pathloss
        if s.o2i_pathloss_enabled:
            pl = pl + self._o2i_loss()
        if s.in_car is not None:
            pl = pl + self._car_loss()
        return pl

    def _car_loss(self) -> Tensor:
        """The car penetration loss [dB] of Section 7.4.3.2, zero outside a car.

        Normal with a 5 dB std around the window type's mean, drawn once per UT
        and shared by all of its links.
        """
        s = self._scenario
        sample = 5.0 * self._randn((s.batch_size, 1, s.num_ut)) + s.car_penetration_loss_mean
        return sample.expand(-1, s.num_bs, -1) * s.in_car.unsqueeze(1).to(self._dtype)

    # ------------------------------------------------------- O2I penetration

    def _o2i_loss(self) -> Tensor:
        """The O2I penetration loss [dB] of Section 7.4.3.1, zero outdoors."""
        s = self._scenario
        indoor = s.indoor.unsqueeze(1).to(self._dtype)
        indoor_loss = 0.5 * s.distance_2d_in
        if self._legacy_o2i:
            # Table 7.4.3-3: a fixed wall, and no random component.
            return 20.0 * indoor + indoor_loss

        fc = s.carrier_frequency / 1e9
        if s.o2i_model == "low":
            materials = ((0.3, 2.0 + 0.2 * fc), (0.7, 5.0 + 4.0 * fc))  # glass, concrete
            std = 4.4
        else:
            iir_glass = 25.4 + 0.11 * fc if s.spec_version == "19.2" else 23.0 + 0.3 * fc
            materials = ((0.7, iir_glass), (0.3, 5.0 + 4.0 * fc))
            std = 6.5
        transmittance = sum(share * 10.0 ** (-loss / 10.0) for share, loss in materials)
        wall_loss = 5.0 - 10.0 * math.log10(transmittance)
        return (wall_loss + self._penetration_random(std)) * indoor + indoor_loss

    def _penetration_random(self, std: float) -> Tensor:
        """The random part of the wall loss [dB], one value per UT."""
        s = self._scenario
        white = self._randn((s.batch_size, 1, s.num_ut))
        sample = (self._o2i_penetration_sqrt @ white.transpose(1, 2)).squeeze(-1)
        return (std * sample).unsqueeze(1).expand(-1, s.num_bs, -1)

    # -------------------------------------------------------- correlations

    def _cross_lsp_correlation_sqrt(self) -> Tensor:
        """The Cholesky factor of the 7x7 cross-LSP correlation of each link."""
        s = self._scenario
        shape = (s.batch_size, s.num_bs, s.num_ut, 7, 7)
        corr = torch.eye(7, dtype=self._dtype, device=self._device).expand(shape).clone()
        for name, row, column in _CROSS_CORRELATIONS:
            value = s.broadcast_params(*s._params.columns(name)).unsqueeze(3).unsqueeze(4)
            mask = torch.zeros(7, 7, dtype=self._dtype, device=self._device)
            mask[row, column] = 1.0
            mask[column, row] = 1.0
            corr = corr + value * mask
        corr = corr.index_select(-2, self._to_standard).index_select(-1, self._to_standard)
        chol, _ = torch.linalg.cholesky_ex(corr, check_errors=False)
        return chol

    def _spatial_lsp_correlation_sqrt(self) -> Tensor:
        """The factors of the UT-by-UT correlation of each LSP, `[b, bs, 7, ut, ut]`.

        Each LSP has its own correlation distance, and only UTs in the same
        state (LoS, NLoS, indoor) and the same spatial region correlate.
        Different base stations never do.
        """
        s = self._scenario
        same_state = self._same_state_pairs()
        distances, filters = [], []
        for name in _CORR_DIST_PARAMS:
            corr_dist = s.broadcast_params(*s._params.columns(name))
            distances.append(-1.0 / corr_dist.unsqueeze(3).expand(-1, -1, -1, s.num_ut))
            eye = torch.eye(s.num_ut, dtype=self._dtype, device=self._device)
            keep = eye.expand(s.batch_size, s.num_bs, -1, -1)
            filters.append(torch.where(same_state, torch.ones_like(keep), keep))
        correlation = torch.exp(
            s.matrix_ut_distance_2d.unsqueeze(1).unsqueeze(2) * torch.stack(distances, dim=2)
        ) * torch.stack(filters, dim=2)
        return self._factor_per_site(correlation)

    def _same_state_pairs(self) -> Tensor:
        """`True` for UT pairs that share a link state and a spatial region."""
        s = self._scenario
        indoor = s.indoor.unsqueeze(1).expand(-1, s.num_bs, -1)
        nlos = ~s.los & ~indoor if s.use_indoor_lsp_params else ~s.los
        pairs = (s.los.unsqueeze(3) & s.los.unsqueeze(2)) | (nlos.unsqueeze(3) & nlos.unsqueeze(2))
        if s.use_indoor_lsp_params:
            pairs = pairs | (indoor.unsqueeze(3) & indoor.unsqueeze(2))
        region = s.ut_spatial_region_ids
        same_region = (region.unsqueeze(-1) == region.unsqueeze(-2)).unsqueeze(1)
        return pairs & same_region

    def _factor_per_site(self, correlation: Tensor) -> Tensor:
        """Factorise one correlation matrix per BS site, reusing it in the site.

        Topology updates share the link state within a site, so co-sited
        sectors have identical matrices and need factorising only once.
        """
        s = self._scenario
        representatives = s.bs_site_representatives
        bs_index = torch.arange(s.num_bs, dtype=torch.int64, device=self._device).reshape(1, -1)
        if not bool((representatives != bs_index).any()):
            return spatial_consistency_matrix_sqrt(correlation)

        chol = torch.empty_like(correlation)
        for batch_index in range(s.batch_size):
            sites, inverse = torch.unique(representatives[batch_index], sorted=True,
                                          return_inverse=True)
            chol[batch_index] = spatial_consistency_matrix_sqrt(
                correlation[batch_index, sites]
            )[inverse]
        return chol

    def _o2i_penetration_correlation_sqrt(self) -> Tensor:
        """The factor of the 10 m correlation of the random wall loss."""
        s = self._scenario
        if not s.spatial_consistency_enabled:
            eye = torch.eye(s.num_ut, dtype=self._dtype, device=self._device)
            return eye.expand(s.batch_size, -1, -1)
        correlation = spatial_consistency_correlation_matrix(
            s.matrix_ut_distance_2d, self._real(10.0), states=s.ut_spatial_region_ids
        )
        return spatial_consistency_matrix_sqrt(correlation)

    def _real(self, value) -> Tensor:
        return torch.as_tensor(value, dtype=self._dtype, device=self._device)

    def _randn(self, shape) -> Tensor:
        return torch.randn(shape, dtype=self._dtype, device=self._device,
                           generator=self._generator)

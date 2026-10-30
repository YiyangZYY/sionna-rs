"""The 3GPP TR 38.901 urban microcell (UMi) street-canyon scenario.

Follows `UMiScenario` in Sionna 2.2.1's
`sionna/phy/channel/tr38901/umi_scenario.py` (kind a, plain PyTorch): the LoS
probability of Table 7.4.2-1, the LSP log-means and log-stds of Table 7.5-6,
the ZSD and ZOD offset of Table 7.5-8, and the basic path loss of Table 7.4.1-1.

Unlike UMa, the effective environment height is always 1 m, so the basic path
loss has no random part.
"""

import torch
from torch import Tensor

from sionna_rs.phy.channel.tr38901.system_level_scenario import SystemLevelScenario

__all__ = ["UMiScenario"]

SPEED_OF_LIGHT = 299_792_458.0


class UMiScenario(SystemLevelScenario):
    """UMi: 10 m base stations below the rooftops, over a 200 m grid.

    Takes the same arguments as `SystemLevelScenario`.
    """

    KIND = "umi"
    los_parameter_file = "UMi_LoS.json"
    nlos_parameter_file = "UMi_NLoS.json"
    o2i_parameter_file = "UMi_O2I.json"

    @property
    def rays_per_cluster(self) -> int:
        return 20

    @property
    def min_2d_in(self) -> Tensor:
        return self._real(0.0)

    @property
    def max_2d_in(self) -> Tensor:
        return self._real(25.0)

    def clip_carrier_frequency_lsp(self, fc: Tensor) -> Tensor:
        """The UMi tables are only specified from 2 GHz up."""
        return torch.clamp(fc, min=2.0)

    @property
    def los_probability(self) -> Tensor:
        """The LoS probability of Table 7.4.2-1, `[batch, num_bs, num_ut]`."""
        d = self.distance_2d_out
        p = 18.0 / d + torch.exp(-d / 36.0) * (1.0 - 18.0 / d)
        return torch.where(d < 18.0, torch.ones_like(p), p)

    def _compute_lsp_log_mean_std(self) -> None:
        """The LSP log-means and log-stds of Table 7.5-6, and the ZOD offset."""
        distance_2d = self.distance_2d
        h_bs, h_ut = self.h_bs.unsqueeze(2), self.h_ut.unsqueeze(1)

        # The ZSD mean is a function of geometry rather than a table entry.
        zsd_los = torch.clamp(-14.8 * (distance_2d / 1000.0) + 0.01 * (h_ut - h_bs).abs() + 0.83,
                              min=-0.21)
        zsd_nlos = torch.clamp(-3.1 * (distance_2d / 1000.0)
                               + 0.01 * torch.clamp(h_ut - h_bs, min=0.0) + 0.2, min=-0.5)
        self.lsp_log_mean = torch.stack([
            self.get_param("muDS"),
            self.get_param("muASD"),
            self.get_param("muASA"),
            torch.zeros_like(distance_2d),  # SF has zero mean.
            self.get_param("muK") / 10.0,  # The tables give K and SF in dB.
            self.get_param("muZSA"),
            torch.where(self.outdoor_los, zsd_los, zsd_nlos),
        ], dim=3)
        self.lsp_log_std = torch.stack([
            self.get_param("sigmaDS"),
            self.get_param("sigmaASD"),
            self.get_param("sigmaASA"),
            self.get_param("sigmaSF") / 10.0,
            self.get_param("sigmaK") / 10.0,
            self.get_param("sigmaZSA"),
            self.get_param("sigmaZSD"),
        ], dim=3)

        # ZOD offset, Table 7.5-8. Zero on a LoS link, which departs at the
        # geometric zenith angle.
        offset = -torch.pow(self._real(10.0),
                            -1.5 * torch.log10(torch.clamp(distance_2d, min=10.0)) + 3.3)
        self.zod_offset = torch.where(self.outdoor_los, torch.zeros_like(offset), offset)

    def _compute_pathloss_basic(self) -> None:
        """The basic path loss [dB] of Table 7.4.1-1."""
        distance_2d, distance_3d = self.distance_2d, self.distance_3d
        fc = self._carrier_frequency
        h_bs, h_ut = self.h_bs.unsqueeze(2), self.h_ut.unsqueeze(1)

        h_e = 1.0  # The effective environment height is fixed in UMi.
        d_bp = 4.0 * (h_bs - h_e) * (h_ut - h_e) * fc / SPEED_OF_LIGHT

        # LoS: free space up to the breakpoint, then a steeper slope.
        log_fc_ghz = torch.log10(self._real(fc / 1e9))
        pl_1 = 32.4 + 21.0 * torch.log10(distance_3d) + 20.0 * log_fc_ghz
        pl_2 = (32.4 + 40.0 * torch.log10(distance_3d) + 20.0 * log_fc_ghz
                - 9.5 * torch.log10(d_bp**2 + (h_bs - h_ut) ** 2))
        pl_los = torch.where(distance_2d < d_bp, pl_1, pl_2)

        pl_nlos = 35.3 * torch.log10(distance_3d) + 22.4 + 21.3 * log_fc_ghz - 0.3 * (h_ut - 1.5)
        # NLoS can never beat LoS.
        self.basic_pathloss = torch.where(self.outdoor_los, pl_los, torch.maximum(pl_los, pl_nlos))

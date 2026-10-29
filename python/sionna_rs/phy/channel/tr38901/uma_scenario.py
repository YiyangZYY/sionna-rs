"""The 3GPP TR 38.901 urban macrocell (UMa) scenario.

Follows `UMaScenario` in Sionna 2.2.1's
`sionna/phy/channel/tr38901/uma_scenario.py` (kind a, plain PyTorch): the LoS
probability of Table 7.4.2-1, the LSP log-means and log-stds of Table 7.5-6,
the ZOD offset, and the basic path loss of Table 7.4.1-1.
"""

import torch
from torch import Tensor

from sionna_rs.phy.channel.tr38901.system_level_scenario import SystemLevelScenario

__all__ = ["UMaScenario"]

SPEED_OF_LIGHT = 299_792_458.0


class UMaScenario(SystemLevelScenario):
    """UMa: 25 m base stations over a 500 m grid, UTs up to the 20th floor.

    Takes the same arguments as `SystemLevelScenario`.
    """

    KIND = "uma"
    los_parameter_file = "UMa_LoS.json"
    nlos_parameter_file = "UMa_NLoS.json"
    o2i_parameter_file = "UMa_O2I.json"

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
        """The UMa tables are only specified from 6 GHz up."""
        return torch.clamp(fc, min=6.0)

    @property
    def los_probability(self) -> Tensor:
        """The LoS probability of Table 7.4.2-1, `[batch, num_bs, num_ut]`.

        A UT above 13 m sees more of the sky, which the `c` term adds back.
        """
        h_ut = self.h_ut
        c = torch.where(h_ut < 13.0, torch.zeros_like(h_ut),
                        ((h_ut - 13.0) / 10.0) ** 1.5).unsqueeze(1)
        d = self.distance_2d_out
        p = (18.0 / d + torch.exp(-d / 63.0) * (1.0 - 18.0 / d)) * (
            1.0 + c * 1.25 * (d / 100.0) ** 3 * torch.exp(-d / 150.0)
        )
        return torch.where(d < 18.0, torch.ones_like(p), p)

    def _compute_lsp_log_mean_std(self) -> None:
        """The LSP log-means and log-stds of Table 7.5-6, and the ZOD offset."""
        distance_2d = self.distance_2d
        h_ut = self.h_ut.unsqueeze(1)

        # The ZSD mean is a function of geometry rather than a table entry, and
        # its LoS and NLoS forms differ only by the constant.
        zsd_mean = lambda offset: torch.clamp(  # noqa: E731
            -2.1 * (distance_2d / 1000.0) - 0.01 * (h_ut - 1.5).abs() + offset, min=-0.5
        )
        self.lsp_log_mean = torch.stack([
            self.get_param("muDS"),
            self.get_param("muASD"),
            self.get_param("muASA"),
            torch.zeros_like(distance_2d),  # SF has zero mean.
            self.get_param("muK") / 10.0,  # The tables give K and SF in dB.
            self.get_param("muZSA"),
            torch.where(self.outdoor_los, zsd_mean(0.75), zsd_mean(0.9)),
        ], dim=3)
        self.lsp_log_std = torch.stack([
            self.get_param("sigmaDS"),
            self.get_param("sigmaASD"),
            self.get_param("sigmaASA"),
            self.get_param("sigmaSF") / 10.0,
            self.get_param("sigmaK") / 10.0,
            self.get_param("sigmaZSA"),
            self._zsd_log_std(),
        ], dim=3)

        # ZOD offset, Table 7.5-6. Zero on a LoS link, which departs at the
        # geometric zenith angle.
        fc = self.clip_carrier_frequency_lsp(self._real(self._carrier_frequency / 1e9))
        log_fc = torch.log10(fc)
        exponent = ((0.208 * log_fc - 0.782) * torch.log10(torch.clamp(distance_2d, min=25.0))
                    + (-0.13 * log_fc + 2.03) - 0.07 * (h_ut - 1.5))
        offset = (7.66 * log_fc - 5.96) - torch.pow(self._real(10.0), exponent)
        self.zod_offset = torch.where(self.outdoor_los, torch.zeros_like(offset), offset)

    def _zsd_log_std(self) -> Tensor:
        """The ZSD log-std, which Table 7.5-6 gives per LoS condition only."""
        sigma_los, sigma_nlos, _ = self._params.columns("sigmaZSD")
        return torch.where(self.outdoor_los, self._real(sigma_los), self._real(sigma_nlos))

    def _sample_environment_height(self) -> Tensor:
        """The effective environment height of Table 7.4.1-1, Note 1.

        It is 1 m with probability `1 / (1 + c)`, and otherwise a uniform draw
        from `{12, 15, ..., h_ut - 1.5}`.
        """
        distance_2d, h_ut = self.distance_2d, self.h_ut.unsqueeze(1)
        shape = (self.batch_size, self.num_bs, self.num_ut)
        g = 1.25 * (distance_2d / 100.0) ** 3 * torch.exp(-distance_2d / 150.0)
        g = torch.where(distance_2d < 18.0, torch.zeros_like(g), g)
        c = torch.where(h_ut < 13.0, torch.zeros_like(g), g * ((h_ut - 13.0) / 10.0) ** 1.5)
        is_one = self._rand(shape) < 1.0 / (1.0 + c)

        num_values = torch.clamp(torch.floor((h_ut - 1.5 - 12.0) / 3.0) + 1.0, min=1.0)
        index = torch.minimum(torch.floor(self._rand(shape) * num_values), num_values - 1.0)
        h_e = torch.where(is_one, torch.ones_like(index), 12.0 + 3.0 * index)
        return self.share_by_bs_site(h_e)

    def _compute_pathloss_basic(self) -> None:
        """The basic path loss [dB] of Table 7.4.1-1."""
        distance_2d, distance_3d = self.distance_2d, self.distance_3d
        fc = self._carrier_frequency
        h_bs, h_ut = self.h_bs.unsqueeze(2), self.h_ut.unsqueeze(1)

        h_e = self._sample_environment_height()
        d_bp = 4.0 * (h_bs - h_e) * (h_ut - h_e) * fc / SPEED_OF_LIGHT

        # LoS: free space up to the breakpoint, then a steeper slope.
        log_fc_ghz = torch.log10(self._real(fc / 1e9))
        pl_1 = 28.0 + 22.0 * torch.log10(distance_3d) + 20.0 * log_fc_ghz
        pl_2 = (28.0 + 40.0 * torch.log10(distance_3d) + 20.0 * log_fc_ghz
                - 9.0 * torch.log10(d_bp**2 + (h_bs - h_ut) ** 2))
        pl_los = torch.where(distance_2d < d_bp, pl_1, pl_2)

        pl_nlos = 13.54 + 39.08 * torch.log10(distance_3d) + 20.0 * log_fc_ghz - 0.6 * (h_ut - 1.5)
        # NLoS can never beat LoS.
        self.basic_pathloss = torch.where(self.outdoor_los, pl_los, torch.maximum(pl_los, pl_nlos))

"""The 3GPP TR 38.901 indoor hotspot (InH) office scenario.

Follows `InHScenario` in Sionna 2.2.1's
`sionna/phy/channel/tr38901/inh_scenario.py` (kind a, plain PyTorch): the
open- or mixed-office LoS probability of Table 7.4.2-1, the LSP log-means and
log-stds of Table 7.5-6, the ZSD of Table 7.5-10, and the basic path loss of
Table 7.4.1-1.

Everything is indoors, so there is no O2I penetration, no O2I parameter
column, and an indoor link can be LoS. The two office variants differ only in
their LoS probability.
"""

import torch
from torch import Tensor

from sionna_rs.phy.channel.tr38901.system_level_scenario import SystemLevelScenario

__all__ = ["InHScenario"]


class InHScenario(SystemLevelScenario):
    """InH: ceiling-mounted base stations in a 120 m x 50 m office.

    Takes the arguments of `SystemLevelScenario` except `o2i_model`, plus:

    :param indoor_scenario: `"open"` or `"mixed"` office, which selects the
        LoS probability.
    """

    KIND = "inh"
    los_parameter_file = "InH_LoS.json"
    nlos_parameter_file = "InH_NLoS.json"
    o2i_parameter_file = "InH_O2I.json"  # Loaded, never read.

    def __init__(self, carrier_frequency: float, indoor_scenario: str, ut_array, bs_array,
                 direction: str, enable_pathloss: bool = True,
                 enable_shadow_fading: bool = True, **kwargs):
        if indoor_scenario not in ("open", "mixed"):
            raise ValueError(f"indoor_scenario must be 'open' or 'mixed', got {indoor_scenario!r}")
        self.indoor_scenario = indoor_scenario
        super().__init__(carrier_frequency, "low", ut_array, bs_array, direction,
                         enable_pathloss, enable_shadow_fading, **kwargs)

    # Every link is indoors, and none of the O2I rules apply.
    native_indoor = True
    use_indoor_lsp_params = False
    indoor_links_can_be_los = True
    indoor_links_use_o2i_zenith_model = False
    o2i_pathloss_enabled = False

    @property
    def rays_per_cluster(self) -> int:
        return 20

    @property
    def min_2d_in(self) -> Tensor:
        return self._real(0.0)

    @property
    def max_2d_in(self) -> Tensor:
        return self._real(0.0)

    def clip_carrier_frequency_lsp(self, fc: Tensor) -> Tensor:
        """Below 6 GHz the InH tables use their 6 GHz values (Table 7.5-6, Note 6)."""
        return torch.clamp(fc, min=6.0)

    @property
    def los_probability(self) -> Tensor:
        """The LoS probability of Table 7.4.2-1, `[batch, num_bs, num_ut]`."""
        d = self.distance_2d
        one = torch.ones_like(d)
        if self.indoor_scenario == "open":
            return torch.where(d <= 5.0, one, torch.where(
                d <= 49.0, torch.exp(-(d - 5.0) / 70.8), 0.54 * torch.exp(-(d - 49.0) / 211.7)))
        return torch.where(d <= 1.2, one, torch.where(
            d < 6.5, torch.exp(-(d - 1.2) / 4.7), 0.32 * torch.exp(-(d - 6.5) / 32.6)))

    def _compute_lsp_log_mean_std(self) -> None:
        """The LSP log-means and log-stds of Tables 7.5-6 and 7.5-10."""
        distance_2d = self.distance_2d
        fc = self.clip_carrier_frequency_lsp(self._real(self._carrier_frequency / 1e9))
        log_fc = torch.log10(1.0 + fc)

        # Table 7.5-10 gives the ZSD directly, as a function of frequency only.
        zsd_mean = torch.where(self.los, -1.43 * log_fc + 2.228, self._real(1.08))
        zsd_std = torch.where(self.los, 0.13 * log_fc + 0.30, self._real(0.36))
        self.lsp_log_mean = torch.stack([
            self.get_param("muDS"),
            self.get_param("muASD"),
            self.get_param("muASA"),
            torch.zeros_like(distance_2d),  # SF has zero mean.
            self.get_param("muK") / 10.0,  # The tables give K and SF in dB.
            self.get_param("muZSA"),
            zsd_mean,
        ], dim=3)
        self.lsp_log_std = torch.stack([
            self.get_param("sigmaDS"),
            self.get_param("sigmaASD"),
            self.get_param("sigmaASA"),
            self.get_param("sigmaSF") / 10.0,
            self.get_param("sigmaK") / 10.0,
            self.get_param("sigmaZSA"),
            zsd_std,
        ], dim=3)
        self.zod_offset = torch.zeros_like(distance_2d)  # Table 7.5-10: none indoors.

    def _compute_pathloss_basic(self) -> None:
        """The basic path loss [dB] of Table 7.4.1-1 (InH-Office)."""
        distance_3d = self.distance_3d
        log_fc_ghz = torch.log10(self._real(self._carrier_frequency / 1e9))
        pl_los = 32.4 + 17.3 * torch.log10(distance_3d) + 20.0 * log_fc_ghz
        pl_nlos = 38.3 * torch.log10(distance_3d) + 17.30 + 24.9 * log_fc_ghz
        # NLoS can never beat LoS.
        self.basic_pathloss = torch.where(self.los, pl_los, torch.maximum(pl_los, pl_nlos))

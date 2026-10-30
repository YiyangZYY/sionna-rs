"""The 3GPP TR 38.901 rural macrocell (RMa) scenario.

Follows `RMaScenario` in Sionna 2.2.1's
`sionna/phy/channel/tr38901/rma_scenario.py` (kind a, plain PyTorch): the LoS
probability of Table 7.4.2-1, the LSP log-means and log-stds of Table 7.5-6,
the ZOD offset of Table 7.5-9, and the basic path loss of Table 7.4.1-1, which
depends on the average street width and building height.

RMa also knows which UTs sit in a car. Their car penetration loss
(Section 7.4.3.2) is drawn by `LSPGenerator` with the rest of the path loss.

NOTE: unlike UMa and UMi, RMa picks the ZSD mean, the SF std and the ZOD offset
by `los`, not `outdoor_los`, so an indoor link takes the NLoS formulas. This
follows Sionna.
"""

import math

import torch
from torch import Tensor

from sionna_rs.phy.channel.tr38901.system_level_scenario import SystemLevelScenario
from sionna_rs.phy.channel.utils import rad_2_deg

__all__ = ["RMaScenario"]

SPEED_OF_LIGHT = 299_792_458.0
# The mean car penetration loss of each window type [dB] (Section 7.4.3.2).
_CAR_LOSS_MEAN = {"ordinary": 9.0, "metallized": 20.0}


class RMaScenario(SystemLevelScenario):
    """RMa: 35 m base stations over a 1732 m grid, most UTs in cars.

    Takes the arguments of `SystemLevelScenario` except `o2i_model`, which is
    always the low-loss model, plus:

    :param average_street_width: average street width W [m], 5 to 50.
    :param average_building_height: average building height h [m], 5 to 50.
    :param car_window_type: `"ordinary"` (9 dB mean car loss) or
        `"metallized"` (20 dB).
    """

    KIND = "rma"
    los_parameter_file = "RMa_LoS.json"
    nlos_parameter_file = "RMa_NLoS.json"
    o2i_parameter_file = "RMa_O2I.json"

    def __init__(
        self,
        carrier_frequency: float,
        ut_array,
        bs_array,
        direction: str,
        enable_pathloss: bool = True,
        enable_shadow_fading: bool = True,
        average_street_width: float = 20.0,
        average_building_height: float = 5.0,
        car_window_type: str = "ordinary",
        **kwargs,
    ):
        super().__init__(carrier_frequency, "low", ut_array, bs_array, direction,
                         enable_pathloss, enable_shadow_fading, **kwargs)
        if car_window_type not in _CAR_LOSS_MEAN:
            raise ValueError("car_window_type must be 'ordinary' or 'metallized', "
                             f"got {car_window_type!r}")
        self.average_street_width = float(average_street_width)
        self.average_building_height = float(average_building_height)
        self.car_window_type = car_window_type
        self.car_penetration_loss_mean = _CAR_LOSS_MEAN[car_window_type]
        self.in_car = None  # [batch, num_ut], bool
        self._explicit_in_car = False

    @property
    def rays_per_cluster(self) -> int:
        return 20

    @property
    def min_2d_in(self) -> Tensor:
        return self._real(0.0)

    @property
    def max_2d_in(self) -> Tensor:
        return self._real(10.0)

    def clip_carrier_frequency_lsp(self, fc: Tensor) -> Tensor:
        """The RMa tables do not depend on the carrier frequency."""
        return fc

    # --------------------------------------------------------------- topology

    def set_topology(self, *args, in_car: Tensor | None = None, **kwargs) -> bool:
        """`SystemLevelScenario.set_topology`, plus the in-car state of each UT.

        :param in_car: `True` where a UT sits in a car, `[batch, num_ut]`. Until
            it is given, every outdoor UT is in a car (Table 7.2-3), and the mask
            follows later `in_state` updates. Once given, it is kept until given
            again. A UT cannot be both indoor and in a car.
        """
        updated = super().set_topology(*args, **kwargs)
        if in_car is not None:
            in_car = torch.as_tensor(in_car, device=self._device)
            if in_car.dtype != torch.bool:
                raise TypeError("in_car must be a bool tensor")
            if in_car.shape != self.ut_loc.shape[:2]:
                raise ValueError("in_car must have shape [batch, num_ut]")
            self.in_car = in_car
            self._explicit_in_car = True
            updated = True
        elif not self._explicit_in_car:
            in_car = ~self.indoor
            updated = updated or self.in_car is None or not torch.equal(in_car, self.in_car)
            self.in_car = in_car
        if bool((self.in_car & self.indoor).any()):
            raise ValueError("a UT cannot be both indoor and in a car")
        return updated

    # ---------------------------------------------------------------- the maths

    @property
    def los_probability(self) -> Tensor:
        """The LoS probability of Table 7.4.2-1, `[batch, num_bs, num_ut]`."""
        d = self.distance_2d_out
        p = torch.exp(-(d - 10.0) / 1000.0)
        return torch.where(d < 10.0, torch.ones_like(p), p)

    def _breakpoint_distance(self) -> Tensor:
        """The breakpoint distance of Table 7.4.1-1, Note 5 [m]."""
        h_bs, h_ut = self.h_bs.unsqueeze(2), self.h_ut.unsqueeze(1)
        return 2.0 * math.pi * h_bs * h_ut * self._carrier_frequency / SPEED_OF_LIGHT

    def _compute_lsp_log_mean_std(self) -> None:
        """The LSP log-means and log-stds of Table 7.5-6, and the ZOD offset."""
        distance_2d = self.distance_2d
        h_ut = self.h_ut.unsqueeze(1)

        zsd_los = torch.clamp(-0.17 * (distance_2d / 1000.0) - 0.01 * (h_ut - 1.5) + 0.22,
                              min=-1.0)
        zsd_nlos = torch.clamp(-0.19 * (distance_2d / 1000.0) - 0.01 * (h_ut - 1.5) + 0.28,
                               min=-1.0)
        self.lsp_log_mean = torch.stack([
            self.get_param("muDS"),
            self.get_param("muASD"),
            self.get_param("muASA"),
            torch.zeros_like(distance_2d),  # SF has zero mean.
            self.get_param("muK") / 10.0,  # The tables give K and SF in dB.
            self.get_param("muZSA"),
            torch.where(self.los, zsd_los, zsd_nlos),
        ], dim=3)

        # The LoS shadow fading is weaker before the breakpoint than after it.
        sf_los = torch.where(distance_2d < self._breakpoint_distance(),
                             self.get_param("sigmaSF1"), self.get_param("sigmaSF2"))
        sf_std = torch.where(self.los, sf_los, self.get_param("sigmaSF")) / 10.0
        self.lsp_log_std = torch.stack([
            self.get_param("sigmaDS"),
            self.get_param("sigmaASD"),
            self.get_param("sigmaASA"),
            sf_std,
            self.get_param("sigmaK") / 10.0,
            self.get_param("sigmaZSA"),
            self.get_param("sigmaZSD"),
        ], dim=3)

        # ZOD offset, Table 7.5-9: the geometry of a 35 m mast over 1.5 m UTs
        # and a 2 m-lower reflection. Zero on a LoS link.
        offset = rad_2_deg(torch.atan(31.5 / distance_2d) - torch.atan(33.5 / distance_2d))
        self.zod_offset = torch.where(self.los, torch.zeros_like(offset), offset)

    def _compute_pathloss_basic(self) -> None:
        """The basic path loss [dB] of Table 7.4.1-1."""
        distance_2d, distance_3d = self.distance_2d, self.distance_3d
        fc_ghz = self._carrier_frequency / 1e9
        h_bs, h_ut = self.h_bs.unsqueeze(2), self.h_ut.unsqueeze(1)
        w, h = self._real(self.average_street_width), self._real(self.average_building_height)
        d_bp = self._breakpoint_distance()

        # LoS: PL1 up to the breakpoint, then PL1 at the breakpoint plus a
        # 40 dB/decade slope.
        def pl_1(d: Tensor) -> Tensor:
            return (20.0 * torch.log10(40.0 * math.pi * d * fc_ghz / 3.0)
                    + torch.clamp(0.03 * h**1.72, max=10.0) * torch.log10(d)
                    - torch.clamp(0.044 * h**1.72, max=14.77)
                    + 0.002 * torch.log10(h) * d)

        pl_2 = pl_1(d_bp) + 40.0 * torch.log10(distance_3d / d_bp)
        pl_los = torch.where(distance_2d < d_bp, pl_1(distance_3d), pl_2)

        pl_nlos = (161.04 - 7.1 * torch.log10(w) + 7.5 * torch.log10(h)
                   - (24.37 - 3.7 * (h / h_bs) ** 2) * torch.log10(h_bs)
                   + (43.42 - 3.1 * torch.log10(h_bs)) * (torch.log10(distance_3d) - 3.0)
                   + 20.0 * math.log10(fc_ghz)
                   - (3.2 * torch.log10(11.75 * h_ut) ** 2 - 4.97))
        # NLoS can never beat LoS.
        self.basic_pathloss = torch.where(self.outdoor_los, pl_los, torch.maximum(pl_los, pl_nlos))

"""The 3GPP TR 38.901 indoor factory (InF) scenario.

Follows `InFScenario` in Sionna 2.2.1's
`sionna/phy/channel/tr38901/inf_scenario.py` (kind a, plain PyTorch). A factory
hall is described by its size and its clutter (machines, shelves), and one of
five sub-scenarios of Table 7.2-4:

- `"SL"` / `"DL"`: sparse / dense clutter, base stations below the clutter;
- `"SH"` / `"DH"`: sparse / dense clutter, base stations above it;
- `"HH"`: both ends above the clutter, so every link is LoS.

The LoS probability (Table 7.4.2-1) comes from the clutter geometry, and the
LSP moments of Table 7.5-6 from the hall's volume-to-surface ratio and the
carrier frequency, so InF reads only its cluster parameters from the tables.
Hall and clutter default to the calibration values of Table 7.8-7; for HH,
which that table leaves out, the defaults are Sionna's own assumptions.

Everything is indoors, as in InH: no O2I penetration and no O2I column.
"""

import torch
from torch import Tensor

from sionna_rs.phy.channel.tr38901.system_level_scenario import SystemLevelScenario

__all__ = ["InFScenario"]

_SUB_SCENARIOS = ("sl", "dl", "sh", "dh", "hh")
# Hall (length, width, height) [m], and clutter (density, size [m], height [m]).
_DEFAULT_HALL = {"sl": (120.0, 60.0, 10.0), "dl": (300.0, 150.0, 10.0),
                 "sh": (300.0, 150.0, 10.0), "dh": (120.0, 60.0, 10.0),
                 "hh": (300.0, 150.0, 10.0)}
_DEFAULT_CLUTTER = {"sl": (0.20, 10.0, 2.0), "dl": (0.60, 2.0, 6.0),
                    "sh": (0.20, 10.0, 2.0), "dh": (0.60, 2.0, 6.0), "hh": (0.0, 1.0, 0.0)}
# The NLoS shadow-fading std [dB] of Table 7.4.1-1; HH has only its LoS value.
_NLOS_SF_STD = {"sl": 5.7, "dl": 7.2, "sh": 5.9, "dh": 4.0, "hh": 4.3}


class InFScenario(SystemLevelScenario):
    """InF: a factory hall with clutter.

    Takes the arguments of `SystemLevelScenario` except `o2i_model`, plus:

    :param factory_scenario: `"SL"`, `"DL"`, `"SH"`, `"DH"` or `"HH"` (any case,
        an `"InF-"` prefix allowed).
    :param hall_dimensions: hall (length, width, height) [m].
    :param clutter_density: fraction of the floor covered by clutter, r.
    :param clutter_size: typical clutter size d_clutter [m].
    :param clutter_height: effective clutter height h_c [m].
    """

    KIND = "inf"
    los_parameter_file = "InF_LoS.json"
    nlos_parameter_file = "InF_NLoS.json"
    o2i_parameter_file = "InF_O2I.json"  # Loaded, never read.

    def __init__(self, carrier_frequency: float, factory_scenario: str, ut_array, bs_array,
                 direction: str, hall_dimensions: tuple[float, float, float] | None = None,
                 clutter_density: float | None = None, clutter_size: float | None = None,
                 clutter_height: float | None = None, enable_pathloss: bool = True,
                 enable_shadow_fading: bool = True, **kwargs):
        sub = factory_scenario.strip().lower().removeprefix("inf-")
        if sub not in _SUB_SCENARIOS:
            raise ValueError("factory_scenario must be 'SL', 'DL', 'SH', 'DH' or 'HH', "
                             f"got {factory_scenario!r}")
        self.factory_scenario = sub
        super().__init__(carrier_frequency, "high", ut_array, bs_array, direction,
                         enable_pathloss, enable_shadow_fading, **kwargs)
        density, size, height = _DEFAULT_CLUTTER[sub]
        self.hall_dimensions = tuple(float(x) for x in (hall_dimensions or _DEFAULT_HALL[sub]))
        self.clutter_density = float(density if clutter_density is None else clutter_density)
        self.clutter_size = float(size if clutter_size is None else clutter_size)
        self.clutter_height = float(height if clutter_height is None else clutter_height)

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
        return fc

    @property
    def los_state_correlation_distance(self) -> Tensor:
        """Half the clutter size (Table 7.6.3.1-2)."""
        return self._real(0.5 * self.clutter_size)

    def _requested_los_state(self, los) -> Tensor | bool:
        """HH is LoS-only, so it refuses a forced NLoS link."""
        los = super()._requested_los_state(los)
        if self.factory_scenario == "hh" and not bool(torch.as_tensor(los).all()):
            raise ValueError("InF-HH is LoS-only and does not support forced NLoS")
        return los

    # ---------------------------------------------------------------- the maths

    @property
    def los_probability(self) -> Tensor:
        """The LoS probability of Table 7.4.2-1, `[batch, num_bs, num_ut]`.

        A ray of length d misses every clutter object with probability
        exp(-d / k), where k = -d_clutter / ln(1 - r). With the base station
        above the clutter (SH, DH) only the part of the ray below the clutter
        height counts, which stretches k by (h_bs - h_ut) / (h_c - h_ut).
        """
        d = self.distance_2d
        if self.factory_scenario == "hh":
            return torch.ones_like(d)
        eps = torch.finfo(self._dtype).eps
        density = min(max(self.clutter_density, 0.0), 1.0 - eps)
        k = self._real(-self.clutter_size / torch.log1p(self._real(-density)))
        if self.factory_scenario in ("sh", "dh"):
            h_bs, h_ut = self.h_bs.unsqueeze(2), self.h_ut.unsqueeze(1)
            k = k * (h_bs - h_ut) / torch.clamp(self.clutter_height - h_ut, min=eps)
        k = torch.clamp(k, min=eps)
        return torch.clamp(torch.exp(-d / k), min=0.0, max=1.0)

    def _by_los(self, los_value, nlos_value) -> Tensor:
        """Pick a LoS or an NLoS value per link, `[batch, num_bs, num_ut]`."""
        shape = (self.batch_size, self.num_bs, self.num_ut)
        return torch.where(self.los, self._real(los_value).expand(shape),
                           self._real(nlos_value).expand(shape))

    def _compute_lsp_log_mean_std(self) -> None:
        """The LSP log-means and log-stds of Table 7.5-6 (InF)."""
        log_fc = torch.log10(self._real(1.0 + self._carrier_frequency / 1e9))
        length, width, height = self.hall_dimensions
        # The delay spread grows with the hall's volume-to-surface ratio V/S.
        v_over_s = length * width * height / (2.0 * (length * width + length * height
                                                     + width * height))
        b = self._by_los
        self.lsp_log_mean = torch.stack([
            b(torch.log10(self._real(26.0 * v_over_s + 14.0)) - 9.35,
              torch.log10(self._real(30.0 * v_over_s + 32.0)) - 9.44),  # DS
            b(1.56, 1.57),  # ASD
            b(-0.18 * log_fc + 1.78, 1.72),  # ASA
            b(0.0, 0.0),  # SF has zero mean.
            b(0.7, 0.0),  # K: 7 dB on LoS links; unused on NLoS ones.
            b(-0.2 * log_fc + 1.5, -0.13 * log_fc + 1.45),  # ZSA
            b(1.35, 1.2),  # ZSD
        ], dim=3)
        self.lsp_log_std = torch.stack([
            b(0.15, 0.19),  # DS
            b(0.25, 0.20),  # ASD
            b(0.12 * log_fc + 0.2, 0.3),  # ASA
            b(0.43, _NLOS_SF_STD[self.factory_scenario] / 10.0),  # SF [dB / 10]
            b(0.8, 0.0),  # K [dB / 10]
            b(0.35, 0.45),  # ZSA
            b(0.35, 0.55),  # ZSD
        ], dim=3)
        self.zod_offset = torch.zeros_like(self.distance_2d)

    def _compute_pathloss_basic(self) -> None:
        """The basic path loss [dB] of Table 7.4.1-1 (InF)."""
        eps = torch.finfo(self._dtype).eps
        log_d = torch.log10(torch.clamp(self.distance_3d, min=eps))
        log_fc = torch.log10(self._real(max(self._carrier_frequency / 1e9, eps)))
        pl_los = 31.84 + 21.50 * log_d + 19.00 * log_fc
        # Each NLoS sub-scenario has its own fit, and can never beat LoS. DL is
        # also bounded below by SL, since denser clutter cannot help.
        pl_sl = 33.0 + 25.5 * log_d + 20.0 * log_fc
        pl_nlos = {
            "sl": lambda: torch.maximum(pl_los, pl_sl),
            "dl": lambda: torch.maximum(torch.maximum(pl_los, pl_sl),
                                        18.6 + 35.7 * log_d + 20.0 * log_fc),
            "sh": lambda: torch.maximum(pl_los, 32.4 + 23.0 * log_d + 20.0 * log_fc),
            "dh": lambda: torch.maximum(pl_los, 33.63 + 21.9 * log_d + 20.0 * log_fc),
            "hh": lambda: pl_los,
        }[self.factory_scenario]()
        self.basic_pathloss = torch.where(self.los, pl_los, pl_nlos)

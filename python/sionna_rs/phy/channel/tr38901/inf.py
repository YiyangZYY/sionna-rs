"""The 3GPP TR 38.901 indoor factory (InF) channel model.

Follows `InF` in Sionna 2.2.1's `sionna/phy/channel/tr38901/inf.py`: a
`SystemLevelChannel` over an `InFScenario`, nothing more.
"""

from sionna_rs.phy.channel.tr38901.inf_scenario import InFScenario
from sionna_rs.phy.channel.tr38901.system_level_channel import SystemLevelChannel

__all__ = ["InF"]


class InF(SystemLevelChannel):
    """Indoor factory channel model. Call `set_topology` before generating channels.

    Takes the arguments of `InFScenario`, with `factory_scenario` (default
    `"SH"`) and the hall and clutter description after `direction` as in
    Sionna (keyword arguments such as `spatial_consistency`, `dtype`,
    `device`, `generator` and `spec_version` pass through to it), plus
    `always_generate_lsp` and `blockage` of `SystemLevelChannel`. Every UT must be indoor.
    """

    def __init__(self, carrier_frequency: float, ut_array, bs_array, direction: str,
                 factory_scenario: str = "SH",
                 hall_dimensions: tuple[float, float, float] | None = None,
                 clutter_density: float | None = None, clutter_size: float | None = None,
                 clutter_height: float | None = None, enable_pathloss: bool = True,
                 enable_shadow_fading: bool = True, always_generate_lsp: bool = False,
                 blockage=None, **kwargs):
        scenario = InFScenario(carrier_frequency, factory_scenario, ut_array, bs_array,
                               direction, hall_dimensions, clutter_density, clutter_size,
                               clutter_height, enable_pathloss, enable_shadow_fading, **kwargs)
        super().__init__(scenario, always_generate_lsp, blockage)

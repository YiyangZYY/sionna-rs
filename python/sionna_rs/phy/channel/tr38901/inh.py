"""The 3GPP TR 38.901 indoor hotspot (InH) office channel model.

Follows `InH` in Sionna 2.2.1's `sionna/phy/channel/tr38901/inh.py`: a
`SystemLevelChannel` over an `InHScenario`, nothing more.
"""

from sionna_rs.phy.channel.tr38901.inh_scenario import InHScenario
from sionna_rs.phy.channel.tr38901.system_level_channel import SystemLevelChannel

__all__ = ["InH"]


class InH(SystemLevelChannel):
    """Indoor office channel model. Call `set_topology` before generating channels.

    Takes the arguments of `InHScenario`, with `indoor_scenario` (`"open"` or
    `"mixed"`) after `direction` as in Sionna (keyword arguments such as
    `spatial_consistency`, `dtype`, `device`, `generator` and `spec_version`
    pass through to it), plus `always_generate_lsp` and `blockage` of `SystemLevelChannel`.
    Every UT must be indoor.
    """

    def __init__(self, carrier_frequency: float, ut_array, bs_array, direction: str,
                 indoor_scenario: str = "open", enable_pathloss: bool = True,
                 enable_shadow_fading: bool = True, always_generate_lsp: bool = False,
                 blockage=None, **kwargs):
        scenario = InHScenario(carrier_frequency, indoor_scenario, ut_array, bs_array,
                               direction, enable_pathloss, enable_shadow_fading, **kwargs)
        super().__init__(scenario, always_generate_lsp, blockage)

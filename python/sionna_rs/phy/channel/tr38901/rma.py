"""The 3GPP TR 38.901 rural macrocell (RMa) channel model.

Follows `RMa` in Sionna 2.2.1's `sionna/phy/channel/tr38901/rma.py`: a
`SystemLevelChannel` over an `RMaScenario`, nothing more.
"""

from sionna_rs.phy.channel.tr38901.rma_scenario import RMaScenario
from sionna_rs.phy.channel.tr38901.system_level_channel import SystemLevelChannel

__all__ = ["RMa"]


class RMa(SystemLevelChannel):
    """Rural macrocell channel model. Call `set_topology` before generating channels.

    Takes the arguments of `RMaScenario`, including its street width,
    building height and car window type (keyword arguments such as
    `spatial_consistency`, `dtype`, `device`, `generator` and `spec_version`
    pass through to it), plus `always_generate_lsp` and `blockage` of `SystemLevelChannel`.
    """

    def __init__(self, carrier_frequency: float, ut_array, bs_array,
                 direction: str, enable_pathloss: bool = True,
                 enable_shadow_fading: bool = True, always_generate_lsp: bool = False,
                 blockage=None, **kwargs):
        scenario = RMaScenario(carrier_frequency, ut_array, bs_array,
                               direction, enable_pathloss, enable_shadow_fading, **kwargs)
        super().__init__(scenario, always_generate_lsp, blockage)

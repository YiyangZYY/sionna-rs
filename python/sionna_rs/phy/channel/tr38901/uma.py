"""The 3GPP TR 38.901 urban macrocell (UMa) channel model.

Follows `UMa` in Sionna 2.2.1's `sionna/phy/channel/tr38901/uma.py`: a
`SystemLevelChannel` over a `UMaScenario`, nothing more.
"""

from sionna_rs.phy.channel.tr38901.uma_scenario import UMaScenario
from sionna_rs.phy.channel.tr38901.system_level_channel import SystemLevelChannel

__all__ = ["UMa"]


class UMa(SystemLevelChannel):
    """Urban macrocell channel model. Call `set_topology` before generating channels.

    Takes the arguments of `UMaScenario` (keyword arguments such as
    `spatial_consistency`, `dtype`, `device`, `generator` and
    `spec_version` pass through to it), plus `always_generate_lsp`
    and `blockage` of `SystemLevelChannel`.
    """

    def __init__(self, carrier_frequency: float, o2i_model: str, ut_array, bs_array,
                 direction: str, enable_pathloss: bool = True,
                 enable_shadow_fading: bool = True, always_generate_lsp: bool = False,
                 blockage=None, **kwargs):
        scenario = UMaScenario(carrier_frequency, o2i_model, ut_array, bs_array,
                               direction, enable_pathloss, enable_shadow_fading, **kwargs)
        super().__init__(scenario, always_generate_lsp, blockage)

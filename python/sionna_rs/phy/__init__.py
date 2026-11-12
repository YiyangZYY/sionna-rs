"""The physical layer, mirroring `sionna.phy`."""

from sionna_rs.phy import (
    channel,
    constants,
    fec,
    isac,
    mapping,
    mimo,
    nr,
    ofdm,
    signal,
    utils,
)
from sionna_rs.phy.constants import (
    ALPHA_MAX,
    BOLTZMANN_CONSTANT,
    DIELECTRIC_PERMITTIVITY_VACUUM,
    H,
    PI,
    SPEED_OF_LIGHT,
)

__all__ = [
    "ALPHA_MAX",
    "BOLTZMANN_CONSTANT",
    "DIELECTRIC_PERMITTIVITY_VACUUM",
    "H",
    "PI",
    "SPEED_OF_LIGHT",
    "channel",
    "constants",
    "fec",
    "isac",
    "mapping",
    "mimo",
    "nr",
    "ofdm",
    "signal",
    "utils",
]

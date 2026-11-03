"""Optical channel models, mirroring `sionna.phy.channel.optical`."""

from sionna_rs.phy.channel.optical.edfa import EDFA
from sionna_rs.phy.channel.optical.fiber import SSFM

__all__ = ["EDFA", "SSFM"]

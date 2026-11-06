"""Linear block codes, mirroring `sionna.phy.fec.linear`."""

from sionna_rs.phy.fec.linear.decoding import OSDecoder
from sionna_rs.phy.fec.linear.encoding import LinearEncoder

__all__ = ["LinearEncoder", "OSDecoder"]

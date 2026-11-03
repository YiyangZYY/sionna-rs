"""Channel constants, mirroring `sionna/phy/channel/constants.py` in Sionna 2.2.1."""

__all__ = ["DEFAULT_L_MIN"]

# The smallest tap lag of a discrete-time channel: six samples before the
# first path, enough to hold the sinc tails of the pulse.
DEFAULT_L_MIN = -6

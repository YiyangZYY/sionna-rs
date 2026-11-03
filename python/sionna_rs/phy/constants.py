"""Physical constants, mirroring `sionna/phy/constants.py` in Sionna 2.2.1.

Sionna takes them from `scipy.constants`; the values here are the same
CODATA 2022 ones, written out so the package does not need scipy.
"""

import math

__all__ = ["ALPHA_MAX", "BOLTZMANN_CONSTANT", "DIELECTRIC_PERMITTIVITY_VACUUM", "H", "PI",
           "SPEED_OF_LIGHT"]

ALPHA_MAX = 32  # Sionna's cap on the alpha of RT materials.
BOLTZMANN_CONSTANT = 1.380649e-23  # [J/K], exact
DIELECTRIC_PERMITTIVITY_VACUUM = 8.8541878188e-12  # [F/m]
H = 6.62607015e-34  # Planck constant [J/Hz], exact
PI = math.pi
SPEED_OF_LIGHT = 299_792_458.0  # [m/s], exact

"""Multicell and indoor topology generation, mirroring `sionna.sys.topology`.

Follows Sionna 2.2.1's `sionna/sys/topology.py` (kind a, plain PyTorch).
"""

from sionna_rs.sys.topology.hex_grid import HexGrid, gen_hexgrid_topology
from sionna_rs.sys.topology.hexagon import Hexagon, convert_hex_coord, get_num_hex_in_grid
from sionna_rs.sys.topology.tr38901_indoor import (
    IndoorFactoryTopology,
    gen_tr38901_indoor_factory_topology,
    gen_tr38901_indoor_office_topology,
)
from sionna_rs.sys.topology.tr38901_multicell import gen_tr38901_multicell_topology

__all__ = [
    "get_num_hex_in_grid",
    "convert_hex_coord",
    "Hexagon",
    "HexGrid",
    "IndoorFactoryTopology",
    "gen_hexgrid_topology",
    "gen_tr38901_multicell_topology",
    "gen_tr38901_indoor_office_topology",
    "gen_tr38901_indoor_factory_topology",
]

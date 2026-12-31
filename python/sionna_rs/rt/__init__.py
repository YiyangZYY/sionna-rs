"""Ray tracing (RT) engine and differentiable wireless propagation, mirroring `sionna.rt`."""

from sionna_rs.rt.antenna_array import AntennaArray, PlanarArray
from sionna_rs.rt.antenna_pattern import (
    AntennaPattern,
    DipolePattern,
    HW_DipolePattern,
    IsoPattern,
    PolarizedAntennaPattern,
    TR38901Pattern,
    antenna_pattern_registry,
    polarization_model_1,
    polarization_model_2,
    polarization_model_registry,
    polarization_registry,
    v_dipole_pattern,
    v_hw_dipole_pattern,
    v_iso_pattern,
    v_tr38901_pattern,
)
from sionna_rs.rt.constants import (
    DEFAULT_BANDWIDTH,
    DEFAULT_FREQUENCY,
    DEFAULT_TEMPERATURE,
    DEFAULT_THICKNESS,
    DEFAULT_TRANSMIT_POWER_DBM,
    EPSILON_FLOAT,
    FREESPACE_IMPEDANCE,
    INVALID_PRIMITIVE,
    INVALID_SHAPE,
    MIN_SEGMENT_LENGTH,
    PI,
    SPEED_OF_LIGHT,
    VACUUM_PERMEABILITY,
    VACUUM_PERMITTIVITY,
    InteractionType,
)
from sionna_rs.rt.radio_devices import RadioDevice, Receiver, Transmitter
from sionna_rs.rt.radio_materials import (
    ITU_MATERIALS_PROPERTIES,
    AbsorberMaterial,
    AbsorberRadioMaterial,
    BackscatteringPattern,
    DirectivePattern,
    ITURadioMaterial,
    LambertianPattern,
    RadioMaterial,
    RadioMaterialBase,
    ScatteringPattern,
    itu_material_properties,
    scattering_pattern_registry,
)
from sionna_rs.rt.path_solvers import Paths, PathSolver
from sionna_rs.rt.radio_map_solvers import (
    CoverageMap,
    MeshRadioMap,
    PlanarRadioMap,
    RadioMap,
    RadioMapSolver,
    trajectory_rss,
)
from sionna_rs.rt.scene import Scene, load_scene, load_scene_from_string
from sionna_rs.rt.network import Network
from sionna_rs.rt.network.engine import Engine
from sionna_rs.rt.network.engine_pool import EnginePool
from sionna_rs.rt.scene_object import SceneObject
from sionna_rs.rt import rcs, scenes, utils

__all__ = [
    "Engine",
    "EnginePool",
    "Network",
    # constants
    "InteractionType",
    "DEFAULT_FREQUENCY",
    "DEFAULT_BANDWIDTH",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_TRANSMIT_POWER_DBM",
    "DEFAULT_THICKNESS",
    "EPSILON_FLOAT",
    "INVALID_SHAPE",
    "INVALID_PRIMITIVE",
    "MIN_SEGMENT_LENGTH",
    "SPEED_OF_LIGHT",
    "PI",
    "VACUUM_PERMITTIVITY",
    "VACUUM_PERMEABILITY",
    "FREESPACE_IMPEDANCE",
    # antennas
    "AntennaPattern",
    "PolarizedAntennaPattern",
    "IsoPattern",
    "DipolePattern",
    "HW_DipolePattern",
    "TR38901Pattern",
    "v_iso_pattern",
    "v_dipole_pattern",
    "v_hw_dipole_pattern",
    "v_tr38901_pattern",
    "polarization_model_1",
    "polarization_model_2",
    "antenna_pattern_registry",
    "polarization_registry",
    "polarization_model_registry",
    "AntennaArray",
    "PlanarArray",
    # radio devices
    "RadioDevice",
    "Transmitter",
    "Receiver",
    # radio materials
    "ITU_MATERIALS_PROPERTIES",
    "itu_material_properties",
    "ScatteringPattern",
    "LambertianPattern",
    "DirectivePattern",
    "BackscatteringPattern",
    "scattering_pattern_registry",
    "RadioMaterialBase",
    "RadioMaterial",
    "ITURadioMaterial",
    "AbsorberMaterial",
    "AbsorberRadioMaterial",
    # scene
    "Scene",
    "SceneObject",
    "load_scene",
    "load_scene_from_string",
    # path solvers
    "PathSolver",
    "Paths",
    # radio map solvers
    "RadioMapSolver",
    "trajectory_rss",
    "RadioMap",
    "PlanarRadioMap",
    "CoverageMap",
    "MeshRadioMap",
    # submodules
    "rcs",
    "scenes",
    "utils",
]

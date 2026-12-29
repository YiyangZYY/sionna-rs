"""Site-level configuration over the Sionna RT 2.2.1 scene transmitter model."""

from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass

import torch

from ..antenna_array import AntennaArray, PlanarArray
from ..radio_devices.transmitter_config import _tensor


@dataclass
class Site:
    """One physical location and the names of its co-channel sectors."""

    scene: object
    names: tuple[str, ...]

    @property
    def power_dbm(self):
        """One value per sector, in sector order."""
        return torch.stack([self.scene.get(n).power_dbm.reshape(()) for n in self.names])

    @power_dbm.setter
    def power_dbm(self, value):
        self.update(power_dbm=value)

    def update(self, *, power_dbm=None, position=None, azimuth_deg=None, downtilt_deg=None) -> None:
        orientation = None
        if downtilt_deg is not None or azimuth_deg is not None:
            orientation = torch.stack([self.scene.get(n).orientation for n in self.names])
        if azimuth_deg is not None:
            orientation[:, 0] = sector_azimuths(self.scene, azimuth_deg, len(self.names)).deg2rad()
        if downtilt_deg is not None:
            orientation[:, 1] = torch.deg2rad(_column(self.scene, downtilt_deg, len(self.names)))
        self.scene.update_transmitters(self.names, orientations=orientation, powers_dbm=power_dbm,
                                       positions=position)

    def mute(self) -> None:
        self.update(power_dbm=-torch.inf)


def sector_azimuths(scene, first, count):
    """Set the first sector's absolute bearing and space the rest uniformly."""
    angle = _tensor(scene, first, "azimuth_deg")
    if angle.ndim:
        raise ValueError("Site azimuth_deg must be a scalar in degrees")
    offsets = torch.arange(count, dtype=scene.dtype, device=scene.device) * (360. / count)
    return (angle + offsets).remainder(360.)


def _column(scene, values, count, field="angles"):
    t = _tensor(scene, values, field)
    if t.shape not in ((), (count,)):
        raise ValueError(f"Expected a real scalar or one value per site ({count})")
    return t.expand(count)


def deploy(scene, positions, names, sectors, power_dbm, azimuth_deg, downtilt_deg, arrays, existing):
    """Validate the full addition before publishing any of its transmitters."""
    if type(sectors) is not int or sectors < 1:
        raise ValueError("sectors must be a positive integer")
    xyz = _tensor(scene, positions, "positions")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
        raise ValueError("positions must be a nonempty [sites, 3] tensor")
    n = len(xyz)
    if len(names) != n or any(not isinstance(k, str) or not k.strip() for k in names):
        raise ValueError("Expected one nonempty name per site")
    if len(set(names)) != n:
        raise ValueError("Site names must be unique")
    groups = {
        name: (name,) if sectors == 1 else tuple(f"{name}/{j}" for j in range(sectors))
        for name in names
    }
    labels = [label for group in groups.values() for label in group]
    if set(existing).intersection(names) or set(existing).intersection(labels):
        raise ValueError("Site name already in use")
    if sectors > 1 and set(names).intersection(labels):
        raise ValueError("Site names and sector names must be distinct")
    if any(scene.get(k) is not None for k in (*names, *labels)):
        raise ValueError("Name already in use in the scene")

    yaw = _column(scene, azimuth_deg, n)[:, None] + torch.arange(
        sectors, dtype=scene.dtype, device=scene.device
    ) * (360. / sectors)
    tilt = _column(scene, downtilt_deg, n)[:, None].expand_as(yaw)
    angles = torch.stack((yaw.remainder(360.), tilt, torch.zeros_like(yaw)), -1).deg2rad().reshape(-1, 3)
    powers = _column(scene, power_dbm, n, "powers_dbm").repeat_interleave(sectors)
    if arrays is None and scene.tx_array is None:
        arrays = PlanarArray(1, 1, pattern="tr38901" if sectors > 1 else "iso",
                             dtype=scene.dtype, device=scene.device)
    elif arrays is not None and not isinstance(arrays, AntennaArray):
        if len(arrays) != n:
            raise ValueError("Expected one array per site")
        arrays = [array for array in arrays for _ in range(sectors)]
    staging = copy(scene)
    staging._transmitters = {}
    staging.set_transmitters(xyz.repeat_interleave(sectors, dim=0), names=labels,
                             powers_dbm=powers, orientations=angles, arrays=arrays)
    scene.add(list(staging.transmitters.values()))
    return {name: Site(scene, group) for name, group in groups.items()}


def expand_sites(sites: Mapping[str, tuple[str, ...]], labels):
    """Accept site or individual sector names, rejecting ambiguous duplicates."""
    if isinstance(labels, str):
        labels = [labels]
    result = []
    for name in labels:
        if name in sites:
            result.extend(sites[name])
        else:
            result.append(name)
    if len(set(result)) != len(result):
        raise ValueError("Overlapping sites or sectors")
    return result

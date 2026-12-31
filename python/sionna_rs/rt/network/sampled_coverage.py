"""Resident Jones transport for Sionna RT 2.2.1 planar coverage maps."""

from dataclasses import dataclass

import torch

from ..radio_map_solvers.angular_specular import AngularLaunch
from ..radio_map_solvers.planar_radio_map import PlanarRadioMap
from .retrace import _freeze_materials


@dataclass(frozen=True)
class Propagation:
    max_depth: int
    samples_per_tx: int
    los: bool
    specular_reflection: bool
    transmission: bool
    diffuse_reflection: bool
    seed: int

    def __post_init__(self):
        if type(self.max_depth) is not int or self.max_depth < 0:
            raise ValueError("max_depth must be a nonnegative integer")
        events = (self.specular_reflection, self.transmission, self.diffuse_reflection)
        if any(type(value) is not bool for value in (*events, self.los)):
            raise TypeError("Propagation switches must be bools")
        if type(self.seed) is not int:
            raise TypeError("seed must be an integer")
        if self.diffuse_reflection and not -(1 << 63) <= self.seed < (1 << 64):
            raise ValueError("seed must be in the range supported by torch.Generator")
        if self.max_depth:
            if type(self.samples_per_tx) is not int or self.samples_per_tx < 1:
                raise ValueError("samples_per_tx must be a positive integer")
            if not any(events):
                raise ValueError("Enable at least one surface interaction or use max_depth=0")
        elif self.transmission or self.diffuse_reflection or not self.los:
            raise ValueError("max_depth=0 requires direct paths only")

    def prepare(self, source, scene, grid):
        if not scene._material_per_object:
            materials = _freeze_materials(source)
            for mat in {id(m): m for m in materials.values() if m is not None}.values():
                mat._detach_from_scene()
                mat.to(scene.device)
                # Fitted non-leaf material values can live outside nn.Parameters.
                for name, value in vars(mat).items():
                    if isinstance(value, torch.Tensor):
                        setattr(mat, name, value.to(scene.device))
            scene._material_per_object = materials
        center, orientation, size, cell_size = (
            t.detach().to(scene.device, copy=True)
            for t in (grid.center, grid.orientation, grid.size, grid.cell_size)
        )
        plane = PlanarRadioMap(scene, center, orientation, size, cell_size)
        launch = AngularLaunch(scene, plane, self.samples_per_tx, self.max_depth, polarized=True,
                               reflection=self.specular_reflection, transmission=self.transmission,
                               diffuse=self.diffuse_reflection, seed=self.seed)
        return plane, launch


@torch.no_grad()
def trace_on_stream(shard, stream):
    """Carry the caller's stream into a worker thread for data-dependent ray hits."""
    with torch.cuda.device(shard.device), torch.cuda.stream(stream):
        return shard.trace()

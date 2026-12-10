"""Triangle-mesh radio map.

Follows `MeshRadioMap` in Sionna RT 2.2.1's
`sionna/rt/radio_map_solvers/mesh_radio_map.py`.
"""

from __future__ import annotations

import torch
from torch import Tensor

from sionna_rs.rt.radio_map_solvers.radio_map import RadioMap


class MeshRadioMap(RadioMap):
    """Per-triangle radio map `[num_tx, num_faces]` on a `SceneObject` mesh."""

    def __init__(self, scene, measurement_surface) -> None:
        super().__init__(scene)
        self._measurement_surface = measurement_surface
        verts = measurement_surface.world_vertices().to(dtype=self._dtype, device=self._device)
        faces = measurement_surface.faces.to(dtype=torch.long, device=self._device)
        tri = verts[faces]  # [F, 3, 3]
        self._cell_centers = tri.mean(dim=1)  # [F, 3]
        e1 = tri[:, 1] - tri[:, 0]
        e2 = tri[:, 2] - tri[:, 0]
        cross = torch.cross(e1, e2, dim=-1)
        self._cell_areas = 0.5 * torch.linalg.norm(cross, dim=-1)
        self._cell_normals = cross / torch.linalg.norm(cross, dim=-1, keepdim=True).clamp_min(1e-9)
        num_tx = len(scene.transmitters)
        self._path_gain = torch.zeros(
            (num_tx, faces.shape[0]), dtype=self._dtype, device=self._device
        )

    @property
    def measurement_surface(self):
        return self._measurement_surface

    @property
    def cell_centers(self) -> Tensor:
        return self._cell_centers

    @property
    def cell_areas(self) -> Tensor:
        return self._cell_areas

    @property
    def cell_normals(self) -> Tensor:
        return self._cell_normals

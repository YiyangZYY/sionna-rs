#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Class representing triangle-mesh objects in a ray-tracing scene.

Ported from ``sionna/rt/scene_object.py`` (Sionna RT 2.2.1).
Pure PyTorch/NumPy implementation with zero Mitsuba or Dr.Jit dependencies.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Tuple
import weakref

import numpy as np
import torch

from .radio_devices import RadioDevice
from .radio_materials import RadioMaterialBase
from .utils.geometry import cross, look_at_orientation, normalize, rotation_matrix
from .utils.meshes import load_mesh
from .utils.misc import _as_float_tensor


class SceneObject:
    r"""Triangle-mesh object in a ray-tracing scene.

    Stores local mesh geometry (``vertices`` ``[V, 3]`` float32 and ``faces``
    ``[F, 3]`` int32), a :class:`~sionna_rs.rt.radio_materials.RadioMaterialBase`,
    and rigid-body + scale pose (``position``, ``orientation``, ``scaling``,
    ``velocity``).

    Can be constructed either from explicit ``vertices`` and ``faces`` arrays
    or from a mesh file ``fname`` (``.ply`` or ``.obj``).
    """

    # Counters for default object names and unique integer object IDs
    NO_NAME_COUNTER: int = 0
    _NEXT_OBJECT_ID: int = 0

    def __init__(
        self,
        name: str | None = None,
        vertices: torch.Tensor | np.ndarray | None = None,
        faces: torch.Tensor | np.ndarray | None = None,
        fname: str | None = None,
        radio_material: RadioMaterialBase | None = None,
        object_id: int | None = None,
        position: torch.Tensor | np.ndarray | Tuple[float, float, float] | None = None,
        orientation: (
            torch.Tensor | np.ndarray | Tuple[float, float, float] | None
        ) = None,
        look_at: Any = None,
        scaling: (
            float | torch.Tensor | np.ndarray | Tuple[float, float, float] | None
        ) = None,
        velocity: (
            torch.Tensor | np.ndarray | Tuple[float, float, float] | None
        ) = None,
        flip_normals: bool = False,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        if (orientation is not None) and (look_at is not None):
            raise ValueError(
                "Only one of `orientation` or `look_at` can be specified."
            )
        if isinstance(look_at, str):
            raise ValueError(
                "A target can only be specified by name once the object has "
                "been added to a scene. Use `SceneObject.look_at()` instead."
            )

        self._dtype: torch.dtype = dtype
        self._device: torch.device = (
            torch.device(device) if device is not None else torch.device("cpu")
        )

        # Load or validate mesh geometry
        if vertices is not None and faces is not None:
            verts_t = _as_float_tensor(
                vertices, dtype=torch.float32, device=self._device
            )
            if verts_t.ndim != 2 or verts_t.shape[1] != 3:
                raise ValueError(
                    f"`vertices` must have shape [V, 3], got {tuple(verts_t.shape)}"
                )
            faces_t = (
                faces.to(dtype=torch.int32, device=self._device)
                if isinstance(faces, torch.Tensor)
                else torch.as_tensor(faces, dtype=torch.int32, device=self._device)
            )
            if faces_t.ndim != 2 or faces_t.shape[1] != 3:
                raise ValueError(
                    f"`faces` must have shape [F, 3], got {tuple(faces_t.shape)}"
                )
            if flip_normals and faces_t.shape[0] > 0:
                faces_t = faces_t[:, [0, 2, 1]].contiguous()
        elif fname is not None:
            ext = os.path.splitext(fname)[1].lower().lstrip(".")
            if ext not in ("ply", "obj"):
                raise ValueError(
                    "Invalid mesh type. Supported types: `ply` and `obj`"
                )
            v_np, f_np = load_mesh(fname, flip_normals=flip_normals)
            verts_t = torch.from_numpy(v_np).to(
                dtype=torch.float32, device=self._device
            )
            faces_t = torch.from_numpy(f_np).to(
                dtype=torch.int32, device=self._device
            )
        else:
            raise ValueError(
                "Either (`vertices`, `faces`) or a mesh filename (`fname`) "
                "must be provided."
            )

        self._vertices: torch.Tensor = verts_t.contiguous()
        self._faces: torch.Tensor = faces_t.contiguous()

        # Object naming
        if name is not None:
            if not isinstance(name, str):
                raise ValueError(
                    f"`name` must be a `str`, found `{type(name)}` instead."
                )
            clean_name = SceneObject.shape_id_to_name(name)
        else:
            clean_name = ""

        if clean_name in ("", "__root__"):
            SceneObject.NO_NAME_COUNTER += 1
            clean_name = f"no-name-{SceneObject.NO_NAME_COUNTER}"
        self._name: str = clean_name

        # Integer object ID
        if object_id is None:
            self._object_id: int = SceneObject._NEXT_OBJECT_ID
            SceneObject._NEXT_OBJECT_ID += 1
        else:
            self._object_id = int(object_id)
            if self._object_id >= SceneObject._NEXT_OBJECT_ID:
                SceneObject._NEXT_OBJECT_ID = self._object_id + 1

        # Radio material
        if radio_material is not None and not isinstance(
            radio_material, RadioMaterialBase
        ):
            raise ValueError(
                "`radio_material` must be an instance of RadioMaterialBase"
            )
        self._radio_material: RadioMaterialBase | None = radio_material

        # Weak reference to owning Scene
        self._scene: Callable[[], Any] = lambda: None

        # Local-space bounding box & center of the base mesh
        if self._vertices.shape[0] > 0:
            self._lcs_min: torch.Tensor = self._vertices.min(dim=0).values
            self._lcs_max: torch.Tensor = self._vertices.max(dim=0).values
            self._lcs_center: torch.Tensor = 0.5 * (self._lcs_min + self._lcs_max)
        else:
            z = torch.zeros(3, dtype=torch.float32, device=self._device)
            self._lcs_min = z.clone()
            self._lcs_max = z.clone()
            self._lcs_center = z.clone()

        # Pose parameters
        self._position: torch.Tensor = self._lcs_center.clone()
        self._orientation: torch.Tensor = torch.zeros(
            3, dtype=torch.float32, device=self._device
        )
        self._scaling: torch.Tensor = torch.ones(
            3, dtype=torch.float32, device=self._device
        )
        self._velocity: torch.Tensor = torch.zeros(
            3, dtype=torch.float32, device=self._device
        )

        # Apply optional initial pose (position first so look_at uses it)
        if position is not None:
            self.position = position
        if scaling is not None:
            self.scaling = scaling
        if look_at is not None:
            self.look_at(look_at)
        elif orientation is not None:
            self.orientation = orientation
        if velocity is not None:
            self.velocity = velocity

    @staticmethod
    def shape_id_to_name(shape_id: str) -> str:
        """Strip Mitsuba's leading ``"mesh-"`` prefix from a shape ID."""
        if shape_id.startswith("mesh-"):
            return shape_id[5:]
        return shape_id

    def _to_vec3(self, v: Any) -> torch.Tensor:
        t = _as_float_tensor(v, dtype=torch.float32, device=self._device)
        if t.ndim == 0:
            t = t.repeat(3)
        elif t.shape != (3,):
            t = t.reshape(3)
        return t

    def _notify_scene_geometry_updated(self) -> None:
        scene = self.scene
        if scene is not None:
            scene.scene_geometry_updated()

    def _detach_from_scene(self) -> None:
        """Clear the reference to the owning scene."""
        self._scene = lambda: None

    @property
    def scene(self) -> Any:
        """Scene to which this object belongs (weak reference)."""
        return self._scene()

    @scene.setter
    def scene(self, scene: Any) -> None:
        if scene is None:
            self._scene = lambda: None
            return
        if (self._scene() is not None) and (self._scene() is not scene):
            raise ValueError(
                f"This object ('{self.name}') is already used by another scene."
            )
        self._scene = weakref.ref(scene)

    @property
    def name(self) -> str:
        """Object name."""
        return self._name

    @property
    def object_id(self) -> int:
        """Unique integer identifier for this object."""
        return self._object_id

    @object_id.setter
    def object_id(self, value: int) -> None:
        self._object_id = int(value)
        self._notify_scene_geometry_updated()

    @property
    def vertices(self) -> torch.Tensor:
        """Base local-space vertex positions, shape ``[V, 3]`` (float32)."""
        return self._vertices

    @property
    def faces(self) -> torch.Tensor:
        """Triangle vertex indices, shape ``[F, 3]`` (int32)."""
        return self._faces

    @property
    def num_vertices(self) -> int:
        """Number of vertices in the mesh."""
        return int(self._vertices.shape[0])

    @property
    def num_faces(self) -> int:
        """Number of triangular faces in the mesh."""
        return int(self._faces.shape[0])

    @property
    def lcs_half_extents(self) -> torch.Tensor:
        """Half-extents of the scaled local-space AABB, shape ``[3]``."""
        if self._vertices.shape[0] == 0:
            return torch.zeros(3, dtype=self._dtype, device=self._device)
        v_min = self._vertices.min(dim=0).values
        v_max = self._vertices.max(dim=0).values
        return (0.5 * (v_max - v_min)).to(dtype=self._dtype, device=self._device) * self._scaling

    @property
    def radio_material(self) -> RadioMaterialBase | None:
        """Radio material assigned to this object."""
        return self._radio_material

    @radio_material.setter
    def radio_material(self, mat: str | RadioMaterialBase) -> None:
        if isinstance(mat, str):
            if self.scene is None:
                raise ValueError(
                    "Material can only be set by name when the object belongs to a scene."
                )
            mat_obj = self.scene.get(mat)
            if mat_obj is None or not isinstance(mat_obj, RadioMaterialBase):
                raise TypeError(f"Unknown radio material '{mat}'")
        elif isinstance(mat, RadioMaterialBase):
            mat_obj = mat
        else:
            raise TypeError(
                "The material must be a material name (str) or an instance of "
                f"RadioMaterialBase, found {type(mat)}"
            )

        if self.scene is not None:
            self.scene.add(mat_obj)
            if self.scene is not mat_obj.scene:
                raise ValueError(
                    "Radio material and object are not part of the same scene"
                )
        self._radio_material = mat_obj
        self._notify_scene_geometry_updated()

    @property
    def position(self) -> torch.Tensor:
        """World-space position ``(x, y, z)`` [m] of the object's center, shape ``[3]``."""
        return self._position

    @position.setter
    def position(self, new_position: Any) -> None:
        self._position = self._to_vec3(new_position)
        self._notify_scene_geometry_updated()

    @property
    def orientation(self) -> torch.Tensor:
        """Orientation Euler angles ``(alpha, beta, gamma)`` [rad], shape ``[3]``."""
        return self._orientation

    @orientation.setter
    def orientation(self, new_orientation: Any) -> None:
        self._orientation = self._to_vec3(new_orientation)
        self._notify_scene_geometry_updated()

    @property
    def scaling(self) -> torch.Tensor:
        """Local-space scaling factors ``(sx, sy, sz)``, shape ``[3]``."""
        return self._scaling

    @scaling.setter
    def scaling(self, new_scaling: Any) -> None:
        s = self._to_vec3(new_scaling)
        if torch.any(s <= 0.0):
            raise ValueError("Scaling must be positive")
        self._scaling = s
        self._notify_scene_geometry_updated()

    @property
    def velocity(self) -> torch.Tensor:
        """Velocity vector ``(vx, vy, vz)`` [m/s], shape ``[3]``."""
        return self._velocity

    @velocity.setter
    def velocity(self, new_velocity: Any) -> None:
        self._velocity = self._to_vec3(new_velocity)

    @property
    def lcs_half_extents(self) -> torch.Tensor:
        """Half-extents [m] of the local-coordinate-system bounding box."""
        return 0.5 * (self._lcs_max - self._lcs_min) * self._scaling

    @property
    def device(self) -> torch.device:
        """Device holding this object's mesh and pose tensors."""
        return self._device

    def to(self, device: torch.device | str) -> SceneObject:
        """Move geometry and pose tensors to ``device`` in place and return ``self``."""
        dev = torch.device(device)
        if dev == self._device:
            return self
        self._device = dev
        self._vertices = self._vertices.to(dev)
        self._faces = self._faces.to(dev)
        self._lcs_min = self._lcs_min.to(dev)
        self._lcs_max = self._lcs_max.to(dev)
        self._lcs_center = self._lcs_center.to(dev)
        self._position = self._position.to(dev)
        self._orientation = self._orientation.to(dev)
        self._scaling = self._scaling.to(dev)
        self._velocity = self._velocity.to(dev)
        return self

    def world_vertices(self) -> torch.Tensor:
        """Return world-space vertices ``[V, 3]`` (float32) after scaling, rotation, and translation."""
        if self._vertices.shape[0] == 0:
            return self._vertices

        # Fast path when pose is untouched
        is_identity_scale = bool(torch.all(self._scaling == 1.0))
        is_identity_rot = bool(torch.all(self._orientation == 0.0))
        is_identity_pos = bool(torch.equal(self._position, self._lcs_center))
        if is_identity_scale and is_identity_rot and is_identity_pos:
            return self._vertices

        v = self._vertices - self._lcs_center
        if not is_identity_scale:
            v = v * self._scaling
        if not is_identity_rot:
            rot_mat = rotation_matrix(self._orientation)
            v = torch.matmul(v, rot_mat.transpose(-1, -2))
        return (v + self._position).contiguous()

    def face_normals(self) -> torch.Tensor:
        """Compute unit face normals ``[F, 3]`` (float32) in world space."""
        if self._faces.shape[0] == 0:
            return torch.zeros((0, 3), dtype=torch.float32, device=self._device)
        v = self.world_vertices()
        idx = self._faces.long()
        v0 = v[idx[:, 0]]
        v1 = v[idx[:, 1]]
        v2 = v[idx[:, 2]]
        n = cross(v1 - v0, v2 - v0)
        return normalize(n)

    def bounding_box(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return world-space axis-aligned bounding box ``(bbox_min, bbox_max)``."""
        if self._vertices.shape[0] == 0:
            z = torch.zeros(3, dtype=torch.float32, device=self._device)
            return z, z.clone()
        v = self.world_vertices()
        return v.min(dim=0).values, v.max(dim=0).values

    def look_at(self, target: Any) -> None:
        """Orient the object so its local +x axis points toward ``target``."""
        if isinstance(target, str):
            if self.scene is None:
                raise ValueError(
                    "Scene is not set: Object must be added to a scene before "
                    "looking at a named target"
                )
            item = self.scene.get(target)
            if item is None:
                raise ValueError(f"Unknown target '{target}'")
            if not isinstance(item, (SceneObject, RadioDevice)):
                raise ValueError(
                    f"Cannot look at '{target}' of type {type(item).__name__}"
                )
            target_pos = item.position
        elif isinstance(target, (SceneObject, RadioDevice)):
            target_pos = target.position
        else:
            target_pos = self._to_vec3(target)

        self.orientation = look_at_orientation(
            self.position, target_pos.to(self._device), "object"
        )

    def clone(self, name: str | None = None) -> SceneObject:
        """Create a deep copy of this object with a new name and object ID."""
        clone_name = name if name is not None else f"{self._name}-clone"
        cloned = SceneObject(
            name=clone_name,
            vertices=self._vertices.clone(),
            faces=self._faces.clone(),
            radio_material=self._radio_material,
            position=self._position.clone(),
            orientation=self._orientation.clone(),
            scaling=self._scaling.clone(),
            velocity=self._velocity.clone(),
            dtype=self._dtype,
            device=self._device,
        )
        return cloned

    def __repr__(self) -> str:
        mat_name = (
            self._radio_material.name if self._radio_material is not None else None
        )
        return (
            f"SceneObject(name={self._name!r}, object_id={self._object_id}, "
            f"vertices={self.num_vertices}, faces={self.num_faces}, "
            f"material={mat_name!r})"
        )

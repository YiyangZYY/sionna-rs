#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Scene container, BVH-backed ray tracing, and scene loading utilities.

Ported from ``sionna/rt/scene.py`` (Sionna RT 2.2.1).
Backed by ``sionna_rs._ops.rt.bvh`` (Rust + CUDA SAH BVH) — zero Mitsuba or
Dr.Jit dependencies.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, Dict, Iterable, Iterator, List, Sequence, Tuple

from scipy.constants import Boltzmann
import torch

from sionna_rs._ops.rt import bvh as _bvh_ops

from . import scenes
from .antenna_array import AntennaArray
from .constants import (
    DEFAULT_BANDWIDTH,
    DEFAULT_FREQUENCY,
    DEFAULT_TEMPERATURE,
    SPEED_OF_LIGHT,
)
from .radio_devices import RadioDevice, Receiver, Transmitter
from .radio_devices import transmitter_config
from .radio_materials import RadioMaterialBase
from .scene_object import SceneObject
from .scene_utils import parse_mitsuba_xml, parse_mitsuba_xml_string
from .utils.misc import dbm_to_watt


class Scene:
    r"""Radio propagation scene holding geometry, materials, radio devices, and BVH.

    Geometry is stored as :class:`~sionna_rs.rt.scene_object.SceneObject`
    instances and lazily compiled into a unified Rust/CUDA SAH BVH
    (:mod:`sionna_rs._ops.rt.bvh`) on ``self.device`` whenever ray tracing is
    invoked or ``scene.bvh`` is accessed.
    """

    def __init__(
        self,
        objects: Iterable[SceneObject] | None = None,
        radio_materials: Dict[str, RadioMaterialBase] | Iterable[RadioMaterialBase] | None = None,
        *,
        frequency: float = DEFAULT_FREQUENCY,
        bandwidth: float = DEFAULT_BANDWIDTH,
        temperature: float = DEFAULT_TEMPERATURE,
        synthetic_array: bool = True,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        self._dtype: torch.dtype = dtype
        self._device: torch.device = (
            torch.device(device) if device is not None else torch.device("cpu")
        )

        # Antenna arrays
        self._tx_array: AntennaArray | None = None
        self._rx_array: AntennaArray | None = None
        self._synthetic_array: bool = bool(synthetic_array)

        # Registries
        self._radio_materials: Dict[str, RadioMaterialBase] = {}
        self._scene_objects: Dict[str, SceneObject] = {}
        self._transmitters: Dict[str, Transmitter] = {}
        self._receivers: Dict[str, Receiver] = {}

        # Physical parameters
        self._frequency: float = DEFAULT_FREQUENCY
        self._bandwidth: float = DEFAULT_BANDWIDTH
        self._temperature: float = DEFAULT_TEMPERATURE
        self.frequency = frequency
        self.bandwidth = bandwidth
        self.temperature = temperature

        # Cached BVH state
        self._bvh: Dict[str, torch.Tensor] | None = None
        self._bvh_dirty: bool = True
        self._num_bvh_faces: int = 0
        self._object_id_to_name: Dict[int, str] = {}
        self._material_per_object: Dict[int, RadioMaterialBase | None] = {}

        # Register initial materials
        if radio_materials is not None:
            mat_iter = (
                radio_materials.values()
                if isinstance(radio_materials, dict)
                else radio_materials
            )
            for mat in mat_iter:
                self._register_material(mat)

        # Register initial objects
        if objects is not None:
            obj_list = list(objects)
            if obj_list:
                self.edit(add=obj_list)

    ###########################################################################
    # Physical & array properties
    ###########################################################################

    @property
    def dtype(self) -> torch.dtype:
        """Default floating-point dtype of the scene."""
        return self._dtype

    @property
    def device(self) -> torch.device:
        """PyTorch device where the BVH and ray-tracing buffers reside."""
        return self._device

    @property
    def frequency(self) -> float:
        """Carrier frequency [Hz]."""
        return self._frequency

    @frequency.setter
    def frequency(self, f: float | torch.Tensor) -> None:
        f_val = float(f.item()) if isinstance(f, torch.Tensor) else float(f)
        if f_val <= 0.0:
            raise ValueError("Frequency must be positive")
        self._frequency = f_val
        for mat in self._radio_materials.values():
            mat.frequency_update(self._frequency)

    @property
    def wavelength(self) -> float:
        """Wavelength [m] corresponding to :attr:`frequency`."""
        return SPEED_OF_LIGHT / self._frequency

    @property
    def wavenumber(self) -> float:
        """Wavenumber [rad/m]."""
        return 2.0 * math.pi / self.wavelength

    @property
    def angular_frequency(self) -> float:
        """Angular frequency [rad/s]."""
        return 2.0 * math.pi * self._frequency

    @property
    def bandwidth(self) -> float:
        """Transmission bandwidth [Hz]."""
        return self._bandwidth

    @bandwidth.setter
    def bandwidth(self, v: float | torch.Tensor) -> None:
        val = float(v.item()) if isinstance(v, torch.Tensor) else float(v)
        if val < 0.0:
            raise ValueError("bandwidth must be non-negative")
        self._bandwidth = val

    @property
    def temperature(self) -> float:
        """Environment temperature [K]."""
        return self._temperature

    @temperature.setter
    def temperature(self, v: float | torch.Tensor) -> None:
        val = float(v.item()) if isinstance(v, torch.Tensor) else float(v)
        if val < 0.0:
            raise ValueError("temperature must be non-negative")
        self._temperature = val

    @property
    def thermal_noise_power(self) -> float:
        """Thermal noise power [W]."""
        return self._temperature * Boltzmann * self._bandwidth

    @property
    def synthetic_array(self) -> bool:
        """Whether synthetic antenna arrays are used during ray tracing."""
        return self._synthetic_array

    @synthetic_array.setter
    def synthetic_array(self, value: bool) -> None:
        self._synthetic_array = bool(value)

    @property
    def tx_array(self) -> AntennaArray | None:
        """Default transmit array. Radio maps can override it per transmitter."""
        return self._tx_array

    @tx_array.setter
    def tx_array(self, array: AntennaArray | None) -> None:
        if array is not None and not isinstance(array, AntennaArray):
            raise TypeError("`array` must be an instance of `AntennaArray`")
        self._tx_array = array

    @property
    def rx_array(self) -> AntennaArray | None:
        """Antenna array shared by all receivers."""
        return self._rx_array

    @rx_array.setter
    def rx_array(self, array: AntennaArray | None) -> None:
        if array is not None and not isinstance(array, AntennaArray):
            raise TypeError("`array` must be an instance of `AntennaArray`")
        self._rx_array = array

    ###########################################################################
    # Registries
    ###########################################################################

    @property
    def objects(self) -> Dict[str, SceneObject]:
        """Shallow copy of scene objects keyed by name."""
        return dict(self._scene_objects)

    @property
    def sensing_targets(self) -> Dict[str, SceneObject]:
        """Shallow copy of sensing targets in the scene, keyed by name."""
        return {
            name: obj
            for name, obj in self._scene_objects.items()
            if hasattr(obj, "scattering_model")
        }

    @property
    def radio_materials(self) -> Dict[str, RadioMaterialBase]:
        """Shallow copy of radio materials keyed by name."""
        return dict(self._radio_materials)

    @property
    def transmitters(self) -> Dict[str, Transmitter]:
        """Shallow copy of transmitters keyed by name."""
        return dict(self._transmitters)

    def validate(self) -> list[str]:
        """Return coverage setup issues without tracing rays or changing the scene."""
        issues = []
        if not self._transmitters:
            issues.append("Add a transmitter before computing coverage")
        if not math.isfinite(self.thermal_noise_power) or self.thermal_noise_power <= 0.:
            issues.append("Check bandwidth and temperature for positive finite thermal noise")
        for name, tx in self._transmitters.items():
            if tx.array is None and self.tx_array is None:
                issues.append(f"{name}: set tx.array or scene.tx_array")
        for registry in (self._transmitters, self._receivers):
            if not registry:
                continue
            names = list(registry)
            for field in ("position", "orientation"):
                rows = torch.stack([getattr(d, field).to(self.device) for d in registry.values()])
                bad = ~torch.isfinite(rows).all(-1)
                for i in bad.nonzero().flatten().tolist():
                    issues.append(f"{names[i]}: nonfinite {field}")
                if field == "orientation":
                    large = (rows.abs() > 2 * math.pi).any(-1) & ~bad
                    for i in large.nonzero().flatten().tolist():
                        issues.append(f"{names[i]}: check orientation units (radians expected)")
        if self._transmitters:
            powers = torch.stack([t.power_dbm.to(self.device).reshape(()) for t in self._transmitters.values()])
            names = list(self._transmitters)
            invalid = ~torch.isfinite(dbm_to_watt(powers.to(self.dtype)))
            for i in invalid.nonzero().flatten().tolist():
                issues.append(f"{names[i]}: invalid power in dBm")
        return issues

    def set_transmitters(
        self, positions, *, names: Sequence[str] | str | None = None,
        powers_dbm=None, orientations=None, velocities=None,
        arrays: AntennaArray | Sequence[AntennaArray | None] | None = None,
    ) -> None:
        """Replace all transmitters with the rows of `positions` [T, 3] in metres.

        Names default to tx0, tx1, ... in row order. Matching names keep their
        transmitter instances. Omitted fields reset to the transmitter defaults.
        Pass `torch.empty(0, 3)` to remove every transmitter.
        """
        transmitter_config.configure(
            self, names, positions, powers_dbm, orientations, velocities, arrays, replace=True
        )

    def update_transmitters(
        self, names: Sequence[str] | str | None = None, *, positions=None,
        powers_dbm=None, orientations=None, velocities=None,
        arrays: AntennaArray | Sequence[AntennaArray | None] | None = None,
    ) -> None:
        """Update named sites, or all sites in scene order. Omitted fields stay unchanged.

        Positions [m], orientations [rad] and velocities [m/s] accept [T, 3]
        or a shared [3] vector. Powers accept [T] or a scalar. Supply a shared
        array or one entry per site, using None entries for the scene default.
        """
        transmitter_config.configure(
            self, names, positions, powers_dbm, orientations, velocities, arrays, replace=False
        )

    @contextmanager
    def temporary_transmitters(
        self, names: Sequence[str] | str | None = None, *, positions=None,
        powers_dbm=None, orientations=None, velocities=None,
        arrays: AntennaArray | Sequence[AntennaArray | None] | None = None,
        replace: bool = False,
    ) -> Iterator[Scene]:
        """Temporarily update sites, or apply `set_transmitters` with `replace=True`.

        Restores membership, order and the original tensor and array references
        on exit. Assign values through the API instead of mutating saved tensors
        or antenna arrays in place.
        """
        if not isinstance(replace, bool):
            raise TypeError("replace must be a bool")
        original = self.transmitters
        states = [(tx, transmitter_config.snapshot(tx)) for tx in original.values()]
        transmitter_config.configure(
            self, names, positions, powers_dbm, orientations, velocities, arrays, replace=replace
        )
        try:
            yield self
        finally:
            self._transmitters = original
            for tx, state in states:
                transmitter_config.restore(tx, state)

    @property
    def receivers(self) -> Dict[str, Receiver]:
        """Shallow copy of receivers keyed by name."""
        return dict(self._receivers)

    def get(
        self, name: str
    ) -> SceneObject | RadioDevice | RadioMaterialBase | None:
        """Retrieve a scene object, radio device, or radio material by name."""
        if name in self._radio_materials:
            return self._radio_materials[name]
        if name in self._scene_objects:
            return self._scene_objects[name]
        if name in self._transmitters:
            return self._transmitters[name]
        if name in self._receivers:
            return self._receivers[name]
        return None

    def _check_name_available(self, item: Any) -> bool:
        """Return True if ``item`` should be added; False if already present.

        Raises ``ValueError`` if another object already uses ``item.name``.
        """
        existing = self.get(item.name)
        if existing is item:
            return False
        if existing is not None:
            raise ValueError(
                f"Name '{item.name}' is already used by another item in the scene."
            )
        return True

    def _register_material(self, mat: RadioMaterialBase) -> None:
        if not self._check_name_available(mat):
            return
        mat.scene = self
        self._radio_materials[mat.name] = mat
        mat.frequency_update(self._frequency)

    def _add_non_geometric_item(self, item: Any) -> None:
        if isinstance(item, RadioMaterialBase):
            self._register_material(item)
        elif isinstance(item, Transmitter):
            if self._check_name_available(item):
                self._transmitters[item.name] = item
        elif isinstance(item, Receiver):
            if self._check_name_available(item):
                self._receivers[item.name] = item
        else:
            raise TypeError(
                "Only SceneObject, Transmitter, Receiver, or RadioMaterialBase "
                f"instances can be added to a scene, got {type(item).__name__}"
            )

    def add(
        self,
        item: (
            SceneObject
            | RadioDevice
            | RadioMaterialBase
            | Iterable[SceneObject | RadioDevice | RadioMaterialBase]
        ),
    ) -> None:
        """Add one or more scene objects, radio devices, or radio materials."""
        items = (
            list(item)
            if isinstance(item, (list, tuple))
            else [item]
        )

        scene_objects: List[SceneObject] = []
        for it in items:
            if isinstance(it, SceneObject):
                if self._check_name_available(it):
                    scene_objects.append(it)
            else:
                self._add_non_geometric_item(it)

        if scene_objects:
            self.edit(add=scene_objects)

    def remove(
        self,
        item: str | SceneObject | Iterable[str | SceneObject],
    ) -> None:
        """Remove one or more scene objects, radio devices, or radio materials."""
        items = list(item) if isinstance(item, (list, tuple)) else [item]

        scene_objects: List[SceneObject] = []
        for it in items:
            if isinstance(it, SceneObject):
                if self._scene_objects.get(it.name) is it:
                    scene_objects.append(it)
                continue

            if not isinstance(it, str):
                raise ValueError(
                    "Items to remove must be specified by name (str) or "
                    f"SceneObject instance, found {type(it)}"
                )

            existing = self.get(it)
            if existing is None:
                continue
            if isinstance(existing, SceneObject):
                scene_objects.append(existing)
            elif isinstance(existing, RadioMaterialBase):
                if existing.is_used:
                    raise ValueError(
                        f"Cannot remove the radio material '{it}' because it "
                        "is still used by at least one object"
                    )
                del self._radio_materials[it]
                existing._detach_from_scene()
            elif isinstance(existing, Transmitter):
                del self._transmitters[it]
            elif isinstance(existing, Receiver):
                del self._receivers[it]
            else:
                raise TypeError(
                    "Only SceneObjects, Transmitters, Receivers, or "
                    "RadioMaterials can be removed"
                )

        if scene_objects:
            self.edit(remove=scene_objects)

    def edit(
        self,
        add: SceneObject | Iterable[SceneObject] | None = None,
        remove: str | SceneObject | Iterable[str | SceneObject] | None = None,
    ) -> None:
        """Dynamically add and/or remove ``SceneObject`` instances and invalidate the BVH."""
        changed = False

        if remove is not None:
            rem_items = (
                [remove]
                if isinstance(remove, (str, SceneObject))
                else list(remove)
            )
            for item in rem_items:
                if isinstance(item, SceneObject):
                    obj = self._scene_objects.get(item.name)
                    if obj is item:
                        del self._scene_objects[item.name]
                        item._detach_from_scene()
                        changed = True
                elif isinstance(item, str):
                    obj = self._scene_objects.pop(item, None)
                    if obj is not None:
                        obj._detach_from_scene()
                        changed = True
                else:
                    raise ValueError(
                        f"Cannot remove object of type {type(item).__name__}; "
                        "expected `str` or `SceneObject`."
                    )

        if add is not None:
            add_items = (
                [add] if isinstance(add, SceneObject) else list(add)
            )
            for obj in add_items:
                if not isinstance(obj, SceneObject):
                    raise ValueError(
                        f"Cannot add object of type {type(obj).__name__}; "
                        "expected `SceneObject`."
                    )
                if not self._check_name_available(obj):
                    continue
                if obj.device != self._device:
                    obj.to(self._device)
                obj.scene = self
                if obj.radio_material is not None:
                    self._register_material(obj.radio_material)
                self._scene_objects[obj.name] = obj
                changed = True

        if changed:
            self.scene_geometry_updated()

    def scene_geometry_updated(self) -> None:
        """Mark the cached BVH dirty so it rebuilds lazily on next use."""
        self._bvh_dirty = True
        self._bvh = None

    ###########################################################################
    # Unified Rust + CUDA BVH & ray tracing
    ###########################################################################

    def _build_bvh(self) -> None:
        """Build and cache the unified BVH across all scene objects."""
        all_verts: List[torch.Tensor] = []
        all_faces: List[torch.Tensor] = []
        all_obj_ids: List[torch.Tensor] = []
        obj_id_to_name: Dict[int, str] = {}
        material_per_obj: Dict[int, RadioMaterialBase | None] = {}

        v_offset = 0
        for obj in self._scene_objects.values():
            obj_id_to_name[obj.object_id] = obj.name
            material_per_obj[obj.object_id] = obj.radio_material

            if obj.num_faces == 0:
                continue

            v = obj.world_vertices().to(dtype=torch.float32, device=self._device)
            f = obj.faces.to(dtype=torch.int32, device=self._device)
            oids = torch.full(
                (obj.num_faces,),
                obj.object_id,
                dtype=torch.int32,
                device=self._device,
            )
            all_verts.append(v)
            all_faces.append(f + v_offset)
            all_obj_ids.append(oids)
            v_offset += int(v.shape[0])

        self._object_id_to_name = obj_id_to_name
        self._material_per_object = material_per_obj

        if not all_faces:
            self._num_bvh_faces = 0
            self._bvh = {
                "node_bounds": torch.zeros((0, 6), dtype=torch.float32, device=self._device),
                "node_meta": torch.zeros((0, 3), dtype=torch.int32, device=self._device),
                "tri_v0": torch.zeros((0, 3), dtype=torch.float32, device=self._device),
                "tri_e1": torch.zeros((0, 3), dtype=torch.float32, device=self._device),
                "tri_e2": torch.zeros((0, 3), dtype=torch.float32, device=self._device),
                "tri_ids": torch.zeros((0, 2), dtype=torch.int32, device=self._device),
            }
        else:
            verts_cat = torch.cat(all_verts, dim=0).contiguous()
            faces_cat = torch.cat(all_faces, dim=0).contiguous()
            obj_ids_cat = torch.cat(all_obj_ids, dim=0).contiguous()
            self._num_bvh_faces = int(faces_cat.shape[0])
            self._bvh = _bvh_ops.build_bvh(verts_cat, faces_cat, obj_ids_cat)

        self._bvh_dirty = False

    @property
    def bvh(self) -> Dict[str, torch.Tensor]:
        """Lazily built and cached unified BVH on :attr:`device`."""
        if self._bvh_dirty or self._bvh is None:
            self._build_bvh()
        return self._bvh

    @property
    def object_id_to_name(self) -> Dict[int, str]:
        """Mapping from BVH integer ``object_id`` to ``SceneObject.name``."""
        if self._bvh_dirty or self._bvh is None:
            self._build_bvh()
        return dict(self._object_id_to_name)

    @property
    def material_per_object(self) -> Dict[int, RadioMaterialBase | None]:
        """Mapping from BVH integer ``object_id`` to its ``RadioMaterialBase``."""
        if self._bvh_dirty or self._bvh is None:
            self._build_bvh()
        return dict(self._material_per_object)

    def _prepare_rays(
        self, orig: Any, direction: Any
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        o = (
            orig.to(dtype=torch.float32, device=self._device)
            if isinstance(orig, torch.Tensor)
            else torch.as_tensor(orig, dtype=torch.float32, device=self._device)
        )
        d = (
            direction.to(dtype=torch.float32, device=self._device)
            if isinstance(direction, torch.Tensor)
            else torch.as_tensor(
                direction, dtype=torch.float32, device=self._device
            )
        )
        return o, d

    def trace_closest(
        self,
        orig: torch.Tensor,
        dir: torch.Tensor,  # pylint: disable=redefined-builtin
        t_min: float = 1e-4,
        t_max: float = 1e9,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Trace closest-hit rays against the scene BVH.

        Returns ``(t, uv, ids, normal)`` where misses have ``t = inf``,
        ``ids = [-1, -1]``, ``uv = 0``, and ``normal = 0``.
        """
        bvh = self.bvh
        o, d = self._prepare_rays(orig, dir)
        if self._num_bvh_faces == 0:
            batch_shape = torch.broadcast_shapes(o.shape[:-1], d.shape[:-1])
            t = torch.full(
                batch_shape, float("inf"), dtype=torch.float32, device=self._device
            )
            uv = torch.zeros(
                (*batch_shape, 2), dtype=torch.float32, device=self._device
            )
            ids = torch.full(
                (*batch_shape, 2), -1, dtype=torch.int32, device=self._device
            )
            normal = torch.zeros(
                (*batch_shape, 3), dtype=torch.float32, device=self._device
            )
            return t, uv, ids, normal
        return _bvh_ops.trace_closest(bvh, o, d, t_min=t_min, t_max=t_max)

    def trace_occluded(
        self,
        orig: torch.Tensor,
        dir: torch.Tensor,  # pylint: disable=redefined-builtin
        t_min: float = 1e-4,
        t_max: float = 1e9,
    ) -> torch.Tensor:
        """Trace occlusion (any-hit) rays against the scene BVH."""
        bvh = self.bvh
        o, d = self._prepare_rays(orig, dir)
        if self._num_bvh_faces == 0:
            batch_shape = torch.broadcast_shapes(o.shape[:-1], d.shape[:-1])
            return torch.zeros(batch_shape, dtype=torch.bool, device=self._device)
        return _bvh_ops.trace_occluded(bvh, o, d, t_min=t_min, t_max=t_max)

    def preview(
        self, ax=None, *, projection=None, radio_map=None, paths=None,
        metric="rss", tx=None, cmap="viridis", vmin=None, vmax=None,
        colorbar=True, show_devices=True, show_labels=False, show_geometry=True,
    ):
        """Draw in world metres on a Matplotlib Axes and return it, without calling show.

        Use an existing 2D or 3D axis or set projection="3d" for a new 3D view.
        For a radio map select rss [dBm], sinr [dB], path_gain [dB] or
        association. Select an individual TX by name or index on full maps.
        """
        from .visualization.preview import draw_scene

        return draw_scene(
            self, ax, projection=projection, radio_map=radio_map, paths=paths,
            metric=metric, tx=tx, cmap=cmap, vmin=vmin, vmax=vmax, colorbar=colorbar,
            show_devices=show_devices, show_labels=show_labels, show_geometry=show_geometry,
        )

    def __repr__(self) -> str:
        return (
            f"Scene(objects={len(self._scene_objects)}, "
            f"materials={len(self._radio_materials)}, "
            f"tx={len(self._transmitters)}, rx={len(self._receivers)}, "
            f"frequency={self._frequency:.3e} Hz, device={self._device})"
        )


def load_scene(
    filename: str | None = None,
    merge_shapes: bool = False,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
    *,
    merge_shapes_exclude_regex: str | None = None,
) -> Scene:
    r"""Load a Mitsuba XML scene into a :class:`Scene`.

    Parameters
    ----------
    filename : str or None, optional
        Path to a Mitsuba XML scene file, or ``None`` / ``scenes.empty`` for
        an empty scene.
    merge_shapes : bool, default ``False``
        If ``True``, shapes sharing the same radio material are merged.
    dtype : torch.dtype, default ``torch.float32``
        Floating-point dtype for materials and tensors.
    device : torch.device or str, optional
        Target PyTorch device (defaults to CPU).
    merge_shapes_exclude_regex : str, optional
        Optional regex of shape names excluded from merging.
    """
    if filename is None or filename == scenes.empty:
        return Scene(dtype=dtype, device=device)

    objects, materials = parse_mitsuba_xml(
        filename,
        merge_shapes=merge_shapes,
        merge_shapes_exclude_regex=merge_shapes_exclude_regex,
        dtype=dtype,
        device=device,
    )
    return Scene(
        objects=objects,
        radio_materials=materials,
        dtype=dtype,
        device=device,
    )


def load_scene_from_string(
    xml_string: str,
    base_dir: str = ".",
    merge_shapes: bool = False,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
    *,
    merge_shapes_exclude_regex: str | None = None,
) -> Scene:
    """Load a :class:`Scene` from a Mitsuba XML string."""
    objects, materials = parse_mitsuba_xml_string(
        xml_string,
        base_dir=base_dir,
        merge_shapes=merge_shapes,
        merge_shapes_exclude_regex=merge_shapes_exclude_regex,
        dtype=dtype,
        device=device,
    )
    return Scene(
        objects=objects,
        radio_materials=materials,
        dtype=dtype,
        device=device,
    )

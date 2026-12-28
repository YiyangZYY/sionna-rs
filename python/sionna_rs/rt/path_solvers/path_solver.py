"""Ray-tracing propagation path solver.

Follows `PathSolver` in Sionna RT 2.2.1's `sionna/rt/path_solvers/path_solver.py`,
combining the Rust Shoot-and-Bounce + Image Method path finder with the
differentiable PyTorch EM field calculator.
"""

from __future__ import annotations

import torch

from sionna_rs._ops.rt import path_solvers as _ps_ops
from sionna_rs.rt.path_solvers.field_calculator import compute_fields
from sionna_rs.rt.path_solvers.paths import Paths


class PathSolver:
    """Computes propagation paths between all transmitters and receivers in a `Scene`."""

    def __call__(
        self,
        scene,
        max_depth: int = 3,
        max_num_paths_per_src: int = 1_000_000,
        samples_per_src: int = 100_000,
        synthetic_array: bool = True,
        los: bool = True,
        specular_reflection: bool = True,
        diffuse_reflection: bool = False,
        refraction: bool = True,
        diffraction: bool = False,
        seed: int = 42,
    ) -> Paths:
        """Compute propagation paths for `scene`.

        Parameters
        ----------
        scene : Scene
            Scene containing transmitters, receivers, antenna arrays, and geometry.
        max_depth : int, default 3
            Maximum number of surface interactions per path.
        max_num_paths_per_src : int, default 1_000_000
            Upper bound on returned paths per `(rx, tx)` pair. The tracing
            implementation also caps each pair at 4096 paths.
        samples_per_src : int, default 100_000
            Number of Fibonacci-sphere candidate rays shot per transmitter.
        synthetic_array : bool, default True
            Use synthetic array phase shifts. Per-element tracing is unavailable.
        los : bool, default True
            Include line-of-sight paths.
        specular_reflection : bool, default True
            Include specular reflection paths (refined via Image Method).
        diffuse_reflection : bool, default False
            Include diffuse scattering paths.
        refraction : bool, default True
            Include transmission/refraction paths through thin slabs.
        diffraction : bool, default False
            Edge diffraction is unavailable in the path solver.
        seed : int, default 42
            Reserved for compatibility. The current solver is deterministic.
        """
        if diffraction:
            raise NotImplementedError("PathSolver does not trace diffraction paths")
        if not synthetic_array:
            raise NotImplementedError("synthetic_array=False requires per-element ray tracing")
        if len(scene.transmitters) == 0 or len(scene.receivers) == 0:
            raise ValueError("Scene must contain at least one transmitter and one receiver")
        if any(tx.array is not None and tx.array is not scene.tx_array
               for tx in scene.transmitters.values()):
            raise NotImplementedError("Per-site arrays are currently supported only by RadioMapSolver")
        if scene.tx_array is None or scene.rx_array is None:
            raise ValueError("Scene `tx_array` and `rx_array` must be set before calling PathSolver")

        tx_pos = torch.stack(
            [tx.position.to(dtype=torch.float32, device=scene.device) for tx in scene.transmitters.values()],
            dim=0,
        )
        rx_pos = torch.stack(
            [rx.position.to(dtype=torch.float32, device=scene.device) for rx in scene.receivers.values()],
            dim=0,
        )

        # Fast-path for LoS-only (`max_depth == 0`): single GPU/CPU BVH any-hit query, zero CPU copies.
        if max_depth == 0:
            num_tx = tx_pos.shape[0]
            num_rx = rx_pos.shape[0]
            dev = scene.device
            if los:
                if scene.bvh["tri_v0"].shape[0] > 0:
                    o = tx_pos.unsqueeze(0).expand(num_rx, num_tx, 3).reshape(-1, 3)
                    d = (rx_pos.unsqueeze(1) - tx_pos.unsqueeze(0)).reshape(-1, 3)
                    occ = scene.trace_occluded(o, d, t_min=1e-4, t_max=1.0 - 1e-4)
                    valid = (~occ).reshape(num_rx, num_tx, 1)
                else:
                    valid = torch.ones((num_rx, num_tx, 1), dtype=torch.bool, device=dev)
                traced = {
                    "vertices": torch.zeros((num_rx, num_tx, 0, 1, 3), dtype=torch.float32, device=dev),
                    "normals": torch.zeros((num_rx, num_tx, 0, 1, 3), dtype=torch.float32, device=dev),
                    "objects": torch.full((num_rx, num_tx, 0, 1), -1, dtype=torch.int32, device=dev),
                    "interactions": torch.zeros((num_rx, num_tx, 0, 1), dtype=torch.int32, device=dev),
                    "valid": valid,
                }
            else:
                traced = {
                    "vertices": torch.zeros((num_rx, num_tx, 0, 0, 3), dtype=torch.float32, device=dev),
                    "normals": torch.zeros((num_rx, num_tx, 0, 0, 3), dtype=torch.float32, device=dev),
                    "objects": torch.full((num_rx, num_tx, 0, 0), -1, dtype=torch.int32, device=dev),
                    "interactions": torch.zeros((num_rx, num_tx, 0, 0), dtype=torch.int32, device=dev),
                    "valid": torch.zeros((num_rx, num_tx, 0), dtype=torch.bool, device=dev),
                }
            return compute_fields(
                scene,
                traced,
                synthetic_array=synthetic_array,
                num_samples=samples_per_src,
            )

        # Cap per-pair paths cleanly to avoid huge dense buffers when max_num_paths_per_src is huge.
        max_paths_per_pair = min(int(max_num_paths_per_src), 4096)

        traced = _ps_ops.trace_paths(
            scene.bvh,
            tx_pos,
            rx_pos,
            max_depth=max_depth,
            num_samples=samples_per_src,
            max_paths_per_pair=max_paths_per_pair,
            los=los,
            specular_reflection=specular_reflection,
            diffuse_reflection=diffuse_reflection,
            refraction=refraction,
        )
        return compute_fields(
            scene,
            traced,
            synthetic_array=synthetic_array,
            num_samples=samples_per_src,
        )

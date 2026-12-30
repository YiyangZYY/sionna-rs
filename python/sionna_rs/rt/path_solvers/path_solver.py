"""Ray-tracing propagation path solver.

Follows `PathSolver` in Sionna RT 2.2.1's `sionna/rt/path_solvers/path_solver.py`,
combining the Rust Shoot-and-Bounce + Image Method path finder with the
differentiable PyTorch EM field calculator.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch

from sionna_rs._ops.rt import path_solvers as _ps_ops
from sionna_rs.rt.path_solvers.diffraction import append_diffraction
from sionna_rs.rt.path_solvers.field_calculator import compute_fields
from sionna_rs.rt.path_solvers.paths import Paths
from sionna_rs.rt.radio_devices import Receiver, Transmitter


class PathSolver:
    """Trace all links in a scene or select individual links with `solve_pairs`."""

    def solve_pairs(
        self, scene, pairs: Iterable[tuple[str, str]], **options,
    ) -> dict[tuple[str, str], Paths]:
        """Trace only the named (transmitter, receiver) pairs, in request order.

        Pass the same keyword options as for a dense solve. Each result has
        singleton RX and TX axes. A transmitter's own array takes precedence
        over the scene default. All receivers share the scene RX array.
        """
        if isinstance(pairs, (str, bytes)):
            raise TypeError("pairs must contain (transmitter, receiver) name pairs")
        requested: list[tuple[str, str]] = []
        by_tx: dict[Transmitter, dict[str, Receiver]] = {}
        for pair in pairs:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2 or not all(
                isinstance(name, str) for name in pair
            ):
                raise TypeError("Each pair must contain a transmitter and receiver name")
            source, target = pair
            tx, rx = scene.get(source), scene.get(target)
            if not isinstance(tx, Transmitter):
                raise ValueError(f"Unknown transmitter {source!r}")
            if not isinstance(rx, Receiver):
                raise ValueError(f"Unknown receiver {target!r}")
            if tx.array is None and scene.tx_array is None:
                raise ValueError(f"Set an array for transmitter {source!r} or scene.tx_array")
            receivers = by_tx.setdefault(tx, {})
            if target in receivers:
                raise ValueError(f"Duplicate pair {(source, target)}")
            receivers[target] = rx
            requested.append((source, target))

        # One shoot-and-bounce pass per source, using the original scene BVH.
        results = {}
        for tx, receivers in by_tx.items():
            array = tx.array if tx.array is not None else scene.tx_array
            paths = self._solve(scene, [tx], list(receivers.values()), array, **options)
            for target, link in zip(receivers, paths._by_receiver(), strict=True):
                results[tx.name, target] = link
        return {key: results[key] for key in requested}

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
        *,
        edge_diffraction: bool = False,
        reflected_diffraction: bool = False,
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
            Include direct TX to wedge to RX paths when max_depth is positive.
            Use reflected_diffraction to include a specular bounce.
        edge_diffraction : bool, default False
            Also include open mesh boundaries. Requires diffraction=True.
        reflected_diffraction : bool, default False
            Include one specular reflection before or after a wedge. Requires
            diffraction, specular reflection and a depth of at least two.
        seed : int, default 42
            Reserved for compatibility. The current solver is deterministic.
        """
        txs = list(scene.transmitters.values())
        rxs = list(scene.receivers.values())
        if any(tx.array is not None and tx.array is not scene.tx_array for tx in txs):
            raise NotImplementedError("Per-site arrays require PathSolver.solve_pairs or RadioMapSolver")
        return self._solve(
            scene, txs, rxs, scene.tx_array, max_depth=max_depth,
            max_num_paths_per_src=max_num_paths_per_src, samples_per_src=samples_per_src,
            synthetic_array=synthetic_array, los=los, specular_reflection=specular_reflection,
            diffuse_reflection=diffuse_reflection, refraction=refraction, diffraction=diffraction,
            seed=seed, edge_diffraction=edge_diffraction, reflected_diffraction=reflected_diffraction,
        )

    @staticmethod
    def _solve(
        scene, txs, rxs, tx_array, *, max_depth=3, max_num_paths_per_src=1_000_000,
        samples_per_src=100_000, synthetic_array=True, los=True, specular_reflection=True,
        diffuse_reflection=False, refraction=True, diffraction=False, seed=42, edge_diffraction=False,
        reflected_diffraction=False,
    ) -> Paths:
        if not isinstance(diffraction, bool) or not isinstance(edge_diffraction, bool):
            raise TypeError("diffraction and edge_diffraction must be bools")
        if edge_diffraction and not diffraction:
            raise ValueError("edge_diffraction requires diffraction=True")
        if not isinstance(reflected_diffraction, bool):
            raise TypeError("reflected_diffraction must be a bool")
        if reflected_diffraction and not (diffraction and specular_reflection and max_depth >= 2):
            raise ValueError("reflected_diffraction requires diffraction=True, "
                             "specular_reflection=True and max_depth >= 2")
        if not synthetic_array:
            raise NotImplementedError("synthetic_array=False requires per-element ray tracing")
        if not txs or not rxs:
            raise ValueError("Scene must contain at least one transmitter and one receiver")
        if tx_array is None or scene.rx_array is None:
            raise ValueError("Scene `tx_array` and `rx_array` must be set before calling PathSolver")

        tx_pos = torch.stack(
            [tx.position.to(dtype=torch.float32, device=scene.device) for tx in txs],
            dim=0,
        )
        rx_pos = torch.stack(
            [rx.position.to(dtype=torch.float32, device=scene.device) for rx in rxs],
            dim=0,
        )

        max_paths_per_pair = min(int(max_num_paths_per_src), 4096)
        # The direct and single-wedge solvers do not need a ray launch.
        if max_depth == 0 or (diffraction and not (specular_reflection or diffuse_reflection or refraction)):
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
        else:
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
        if diffraction and max_depth > 0:
            traced = append_diffraction(
                scene, traced, txs, rxs, max_paths_per_pair, edge_diffraction, reflected_diffraction,
            )
        return compute_fields(
            scene, traced, tx_list=txs, rx_list=rxs, tx_array=tx_array,
            synthetic_array=synthetic_array, num_samples=samples_per_src,
        )

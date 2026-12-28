"""Convert Sionna RT 2.2.1-style Paths and RadioMap tensors to world-space geometry."""

from colorsys import hsv_to_rgb
from numbers import Real

import numpy as np
import torch

from sionna_rs.rt import InteractionType, Paths, RadioMap, Scene


def tx_colors(count: int) -> np.ndarray:
    """Use golden-angle hue spacing so adding a TX preserves earlier colors."""
    return np.array([
        [round(255 * c) for c in hsv_to_rgb((0.06 + i * 0.61803398875) % 1, 0.76, 0.98)]
        for i in range(count)
    ], dtype=np.uint8).reshape(-1, 3)


def check_scene(scene: Scene, radio_map: RadioMap | None, paths: Paths | None) -> None:
    tx = scene.transmitters
    if radio_map is not None:
        if not tx or tuple(tx) != radio_map.tx_names:
            raise ValueError("scene transmitters must match the radio map names and order")
        positions = torch.stack([t.position.to(radio_map.tx_positions) for t in tx.values()])
        if not torch.equal(positions, radio_map.tx_positions):
            raise ValueError("transmitter positions changed since the radio map was solved")
    if paths is not None and (paths.num_tx != len(tx) or paths.num_rx != len(scene.receivers)):
        raise ValueError("path transmitter and receiver counts must match the scene")


def path_strips(paths: Paths, tx: np.ndarray, rx: np.ndarray):
    """Yield one batch per transmitter. A zero-depth path joins TX and RX directly."""
    valid = paths.valid.detach().cpu().numpy()
    interactions = paths.interactions.detach().cpu().numpy() != int(InteractionType.NONE)
    vertices = paths.vertices.detach().cpu().numpy()
    for t, start in enumerate(tx):
        strips = []
        for r, p in np.argwhere(valid[:, t]):
            bends = vertices[r, t, :, p][interactions[r, t, :, p]]
            strips.append(np.vstack((start, bends, rx[r])))
        if strips:
            yield t, strips


def voxel_boxes(centers, size) -> tuple[np.ndarray, float] | None:
    """Sparse occupied cube centers in metres, independent of scene geometry."""
    if centers is None and size is None:
        return None
    if centers is None or not isinstance(size, Real) or isinstance(size, bool) or not np.isfinite(size) or size <= 0:
        raise ValueError("provide voxel_centers and a finite, positive voxel_size in metres")
    xyz = torch.as_tensor(centers).detach().to(device="cpu", dtype=torch.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not torch.isfinite(xyz).all():
        raise ValueError("voxel_centers must be finite [N, 3] world coordinates")
    return xyz.numpy(), float(size)

"""Save an RT snapshot to a local Rerun recording without starting a viewer."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from sionna_rs.rt import Paths, PlanarRadioMap, RadioMap, Scene
from sionna_rs.rt.visualization.coverage import color_scale, select_coverage
from sionna_rs.rt.visualization.geometry import check_scene, path_strips, tx_colors, voxel_boxes


def _positions(devices) -> np.ndarray:
    if not devices:
        return np.empty((0, 3), dtype=np.float32)
    return torch.stack([d.position for d in devices.values()]).float().cpu().numpy()


def _record(rr, rec, scene, radio_map, paths, voxels, coverage):
    def log(entity, *data):
        rec.log(entity, *data, static=True, strict=True)

    log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP)
    for name, obj in scene.objects.items():
        if obj.num_faces:
            log(["world", "mesh", name], rr.Mesh3D(
                vertex_positions=obj.world_vertices().float().cpu().numpy(),
                triangle_indices=obj.faces.cpu().numpy().astype(np.uint32),
                albedo_factor=[154, 164, 178],
            ))

    tx = _positions(scene.transmitters)
    rx = _positions(scene.receivers)
    colors = tx_colors(len(tx))
    for group, devices, xyz, color in (
        ("tx", scene.transmitters, tx, colors),
        ("rx", scene.receivers, rx, [255, 255, 255]),
    ):
        if devices:
            log(f"world/{group}", rr.Points3D(
                xyz, colors=color, labels=list(devices), show_labels=True, radii=rr.Radius.ui_points(7),
            ))

    if radio_map is not None:
        centers = radio_map.cell_centers.reshape(-1, 3).float().cpu().numpy()
        radius = (0.49 * float(radio_map.cell_size.min()) if isinstance(radio_map, PlanarRadioMap)
                  else rr.Radius.ui_points(3))
        if coverage is None:
            serving = radio_map.cell_ind.reshape(-1).cpu().numpy()
            covered = serving >= 0
            if covered.any():
                log("world/serving_tx", rr.Points3D(
                    centers[covered], colors=colors[serving[covered]], radii=radius, point_shading="Flat",
                ))
        else:
            name = ["best"] if coverage.transmitter is None else ["tx", coverage.transmitter]
            if coverage.values.size:
                rgb, legend = color_scale(coverage)
                key = f"{coverage.metric}_{coverage.unit}"
                log(["world", "coverage", *name, coverage.metric], rr.Points3D(
                    centers[coverage.mask], colors=rgb, radii=radius, point_shading="Flat",
                ), rr.AnyValues(**{key: coverage.values}))
                log(["legend", *name, coverage.metric], rr.Image(legend))
            else:
                log(["legend", *name, coverage.metric], rr.TextDocument("No covered cells"))

    if paths is not None:
        names = tuple(scene.transmitters)
        for index, strips in path_strips(paths, tx, rx):
            log(["world", "paths", names[index]], rr.LineStrips3D(
                strips, colors=colors[index], radii=rr.Radius.ui_points(1.5),
            ))

    if voxels is not None and len(voxels[0]):
        centers, size = voxels
        log("world/voxels", rr.Boxes3D(
            centers=centers, sizes=[size] * 3, colors=[136, 162, 184], fill_mode="Solid",
        ))


@torch.no_grad()
def save_rrd(
    scene: Scene,
    filename: str | Path,
    *,
    radio_map: RadioMap | None = None,
    metric: str | None = None,
    tx: int | str | None = None,
    value_range: tuple[float, float] | None = None,
    paths: Paths | None = None,
    voxel_centers: torch.Tensor | np.ndarray | None = None,
    voxel_size: float | None = None,
) -> Path:
    """Save a static 3D scene in metres to a local .rrd file, replacing any previous file.

    Install the optional `viz` extra. Use an unchanged scene from the same solve.
    By default samples identify the strongest transmitter by RSS. Set metric to
    "path_gain" (dB), "rss" (dBm), "interference" (dBm) or "sinr" (dB) for numeric coloring with the
    optional plot extra. Select a transmitter by name or row, or omit tx to
    show the per-cell maximum. Passing tx or value_range alone selects RSS.
    The optional value_range limits the colors in display units. Uncovered
    cells are omitted. Device movements after path solving cannot be detected.
    Optional voxel centers [N, 3] and cube size are a display overlay only.
    """
    path = Path(filename)
    if path.suffix != ".rrd":
        raise ValueError("filename must end with .rrd")
    check_scene(scene, radio_map, paths)
    coverage = select_coverage(radio_map, metric, tx, value_range)
    voxels = voxel_boxes(voxel_centers, voxel_size)
    try:
        import rerun as rr
    except ModuleNotFoundError as exc:
        if exc.name != "rerun":
            raise
        raise ImportError("save_rrd requires the viz extra (pip install rerun-sdk==0.47.0)") from exc

    # Keep the caller's global recording intact. Finalize the footer before
    # exposing the file so a failed export cannot replace a working recording.
    with TemporaryDirectory(dir=path.parent) as temp:
        output = Path(temp) / "scene.rrd"
        rec = rr.RecordingStream("sionna-rs")
        if not rec.is_enabled():
            raise RuntimeError("Rerun recording is disabled")
        try:
            rec.save(output)
            _record(rr, rec, scene, radio_map, paths, voxels, coverage)
            rec.flush()
        finally:
            rec.disconnect()
        output.replace(path)
    return path

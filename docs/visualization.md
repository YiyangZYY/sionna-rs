# Inspect a multi-transmitter scene

`save_rrd` writes a static snapshot in metres. Run the simulation on a headless host and open the resulting file with the [Rerun viewer](https://github.com/rerun-io/rerun) on a workstation. The optional SDK handles recording, mesh display, camera controls, visibility and object inspection. The simulation package can run without it.

Install a wheel from this checkout using the [build instructions](../README.md). Install its `viz` extra or add the matching SDK to the same environment.

```bash
python -m pip install rerun-sdk==0.47.0
```

```python
import sionna_rs.rt as rt
from sionna_rs.rt.visualization import save_rrd

scene = rt.load_scene(rt.scenes.simple_reflector, device="cpu")
scene.tx_array = scene.rx_array = rt.PlanarArray(
    num_rows=1, num_cols=1, pattern="iso", polarization="V",
)
scene.add(rt.Transmitter("west", position=[-0.6, 0, 1]))
scene.add(rt.Transmitter("east", position=[0.6, 0, 1]))
scene.add(rt.Receiver("mobile", position=[0, 0.25, 1]))
coverage = rt.RadioMapSolver()(
    scene, center=[0, 0, 0.5], size=[4, 2], cell_size=[0.1, 0.1], max_depth=0,
)
paths = rt.PathSolver()(scene, max_depth=1, samples_per_src=4096, refraction=False)
save_rrd(scene, "coverage.rrd", radio_map=coverage, paths=paths)
```

Run `rerun coverage.rrd` and toggle the layers under `world`.

| Layer | Meaning |
|---|---|
| `mesh` | Triangle meshes with scene transforms applied. Neutral shading carries no material information. |
| `tx`, `rx` | Named devices. Transmitter colors follow the scene's insertion order. |
| `serving_tx` | A sample at each covered cell center, colored by the transmitter with the highest received power. Ties go to the first row. Uncovered cells are omitted. |
| `paths` | One line per valid path through its actual interaction vertices. Select a transmitter by name. |
| `voxels` | Optional occupied cubes supplied by the caller. |

The example displays a direct-path map and direct plus reflected paths. To compare power settings, export another recording with `radio_map=coverage.with_tx_powers_dbm({"west": 15.0})`. Positions and transmitter names must match the map. Use the same scene and device order that produced the paths. Path counts are checked, but paths alone cannot identify moved devices or changed geometry.

Export copies tensors to CPU and includes the supplied geometry. Large path sets can dominate host memory. Reduce the number of paths at solve time if needed. The destination directory must exist. A successful export replaces any previous file at that path.

## Voxels and engine selection

For a sparse occupancy overlay, pass `voxel_centers=[[0, 0, 0], [0.1, 0, 0]]` and `voxel_size=0.1` to `save_rrd`. The centers are world coordinates and the size is the edge length in metres. This layer has no effect on ray intersections, reflection or power. A 512³ dense float32 field alone occupies 512 MiB. Exporting one box per cell would additionally require 1.5 GiB for float32 centers. Keep dense fields out of this interface.

| Option | Decision |
|---|---|
| [Rerun SDK](https://rerun.com/docs/log/tutorial) and Rust viewer | Use the existing viewer and local recording format now. Only the optional Python SDK is added. Verify the saved file by reading its Arrow chunks with `pytest python/tests/rt/test_visualization.py`. |
| [Bevy](https://bevy.org/) | Consider for a future editing application that needs interactive device movement, a real-time scene graph or custom shaders. That would require maintaining an application and mapping editor state back to the solver. |
| [dot_vox](https://docs.rs/dot_vox/latest/dot_vox/) and [block-mesh](https://docs.rs/block-mesh/latest/block_mesh/) | Defer MagicaVoxel `.vox` file import. If requested, use the Rust parser and greedy surface meshing. Specify the world scale, axis conventions and palette-to-radio-material mapping before using imported geometry in a solver. Compare path lengths and occlusion against the original triangle mesh before accepting any discretized scene. |

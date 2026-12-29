# Inspect a multi-transmitter scene

## Plot on Matplotlib axes

Install the `plot` extra or `matplotlib>=3.8`. The following example uses two axes, adds a route in world coordinates and saves a figure without opening a window.

```python
import matplotlib.pyplot as plt
import sionna_rs.rt as rt

scene = rt.load_scene(rt.scenes.simple_street_canyon)
scene.tx_array = rt.PlanarArray(1, 1)
scene.set_transmitters([[-40., 0., 12.], [40., 0., 8.]], names=["west", "east"])
grid = rt.RadioMapSolver()(
    scene, center=[0., 0., 1.5], size=[140., 96.], cell_size=[1., 1.], max_depth=0,
)
fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
scene.preview(ax=left, radio_map=grid, metric="association", show_labels=True)
scene.preview(ax=right, radio_map=grid, metric="rss", cmap="viridis", vmin=-55, vmax=-15)
left.set_title("Serving transmitter")
right.set_title("Strongest received power")
right.plot([-65, 65], [4, 4], "--", color="white", linewidth=1.5)
fig.savefig("street.png", dpi=160)
```

`scene.preview()` creates and returns a Matplotlib Axes. Supply `ax` to draw on that axis and get it back. The caller owns `show()`, `savefig()` and `close()`. The default view projects world coordinates onto XY in metres. Set `projection="3d"` or pass a 3D axis to draw the scene in XYZ. Use `paths=paths` for propagation lines. Set `show_geometry=False`, `show_devices=False` or `colorbar=False` to hide those layers. To share a colorbar across panels, pass the same limits, hide individual colorbars and use the underlying Matplotlib map artist with `fig.colorbar`.

The default map metric is RSS in dBm. Choose `metric="sinr"` for dB or `metric="association"` for serving-site colors. Use `metric="interference"` for the combined power of all transmitters except the serving site in dBm. It excludes thermal noise and takes no `tx` argument. Full maps also support `metric="path_gain"` in dB and `tx="west"` or a row index for RSS, SINR and path gain. Zero and nonfinite values are masked. Planar cells follow the actual rotation and size. Full mesh maps use projected triangles. Streaming mesh maps and all 3D map views use cell centers. Each preview copies the selected data to CPU. Recompute paths after moving devices or changing geometry.

## Compare power settings and inspect a cell

Continue with the full `grid` above. Changing the west transmitter's power reuses the solved path gains. Both full and streaming maps can draw directly on your axes without a scene. Each plotting method returns the axes it used.

```python
changed = grid.with_tx_powers_dbm({"west": 20.})
fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
changed.plot("interference", ax=axes[0, 0])
changed.plot_diff(grid, "sinr", ax=axes[0, 1])
changed.plot_outage(-5., "sinr", ax=axes[1, 0])
grid.plot_cdf("sinr", ax=axes[1, 1], label="Before")
changed.plot_cdf("sinr", ax=axes[1, 1], label="After")
axes[1, 1].legend()
fig.savefig("comparison.png", dpi=160)
print(changed.explain([0., 0., 1.5], top_k=2))
```

- `changed.plot_diff(grid)` shows the new value minus the old value in dB. Both maps must have matching cell centers and planar cell vectors. Cells without positive finite values in both maps are masked.
- `plot_outage` marks cells below the threshold in dB for SINR or dBm for RSS. It includes cells with zero or nonfinite values. `plot_cdf` gives equal weight to each positive finite sample and raises `ValueError` if none remain.
- `explain` takes a world position in metres on the measurement plane. Its dictionary identifies the containing cell by `(row, column)` and center, the serving site, received power, interference, thermal noise and SINR. Full maps also report transmit power, path gain and the strongest interferers. Streaming maps return `None` for those discarded details. Zero power is `-inf` dBm and an uncovered cell has `serving_tx=None`. This query uses the sampled cell without tracing new paths and works without Matplotlib.

## Inspect a recording with Rerun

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

The example displays a direct-path map and direct plus reflected paths. To compare power settings, export another recording with `radio_map=coverage.with_tx_powers_dbm({"west": 15.0})`. Transmitter positions, names and order must match the map. The exporter checks the TX and RX counts in `paths`. Paths store interaction vertices without the original device coordinates. Recompute paths after moving a TX or RX, reordering devices or changing scene geometry, even if the device counts stay the same.

Export copies tensors to CPU and includes the supplied geometry. Large path sets can dominate host memory. Reduce the number of paths at solve time if needed. The destination directory must exist. A successful export replaces any previous file at that path.

## Compare coverage by transmitter

For quantitative colors, also install the `plot` extra (`matplotlib>=3.8`). Use the same scale across views so the same color means the same received power.

```python
for tx in coverage.tx_names:
    save_rrd(scene, f"{tx}.rrd", radio_map=coverage, metric="rss", tx=tx,
             value_range=(-60, -10))
save_rrd(scene, "first-sinr.rrd", radio_map=coverage, metric="sinr", tx=0)
save_rrd(scene, "best-gain.rrd", radio_map=coverage, metric="path_gain")
```

Choose `tx` by name or zero-based map row. Selecting a transmitter shows its values even in cells served by another station. Leave `tx` out for the maximum of the chosen metric in each cell. Supplying only `tx` or `value_range` selects RSS. Omit all three options for the original serving-station colors. These options affect the map layer only.

| Metric | Value stored with each point | Conversion |
|---|---|---|
| `path_gain` | `path_gain_dB` | 10 log₁₀ of linear gain |
| `rss` | `rss_dBm` | 10 log₁₀ of power in watts + 30 |
| `interference` | `interference_dBm` | 10 log₁₀ of total non-serving power in watts + 30 |
| `sinr` | `sinr_dB` | 10 log₁₀ of the linear signal-to-interference-plus-noise ratio |

Open `world/coverage` to inspect the samples and `legend` for the corresponding color scale. The two limits in `value_range` clip the colors while preserving the original numeric values. By default the scale spans all positive finite samples converted to the displayed units. A constant map gets a scale of ±0.5 dB around its value. Zero and nonfinite samples are omitted. A fully muted RSS map produces a “No covered cells” notice.

## Voxels and engine selection

For a sparse occupancy overlay, pass `voxel_centers=[[0, 0, 0], [0.1, 0, 0]]` and `voxel_size=0.1` to `save_rrd`. The centers are world coordinates and the size is the edge length in metres. This layer has no effect on ray intersections, reflection or power. A 512³ dense float32 field alone occupies 512 MiB. Exporting one box per cell would additionally require 1.5 GiB for float32 centers. Keep dense fields out of this interface.

| Option | Decision |
|---|---|
| [Rerun SDK](https://rerun.com/docs/log/tutorial) and Rust viewer | Use the existing viewer and local recording format now. Only the optional Python SDK is added. Verify the saved file by reading its Arrow chunks with `pytest python/tests/rt/test_visualization.py`. |
| [Bevy](https://bevy.org/) | Consider for a future editing application that needs interactive device movement, a real-time scene graph or custom shaders. That would require maintaining an application and mapping editor state back to the solver. |
| [dot_vox](https://docs.rs/dot_vox/latest/dot_vox/) and [block-mesh](https://docs.rs/block-mesh/latest/block_mesh/) | Defer MagicaVoxel `.vox` file import. If requested, use the Rust parser and greedy surface meshing. Specify the world scale, axis conventions and palette-to-radio-material mapping before using imported geometry in a solver. Compare path lengths and occlusion against the original triangle mesh before accepting any discretized scene. |

# Multi-transmitter coverage

[Sionna RT 2.2.1](https://github.com/NVlabs/sionna-rt/blob/v2.2.1/src/sionna/rt/radio_map_solvers/radio_map_solver.py) supports multiple transmitters, including per-transmitter precoders. Its sampler launches a ray budget proportional to the number of transmitters. Here you can limit the number of transmitters in a batch, then compare changes in power without tracing the same geometry again.

## Two sites, two beams

```python
import torch
import sionna_rs.rt as rt

scene = rt.load_scene(rt.scenes.simple_street_canyon)
scene.frequency = 3.5e9
scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=2, pattern="iso", polarization="V")
scene.set_transmitters([[-53., 0., 12.], [53., 0., 12.]],
                       names=["west", "east"], powers_dbm=30.)
weights = torch.tensor([[1., 1.], [1., 1j]]) / 2**0.5
solver = rt.RadioMapSolver()
grid = dict(center=[0., 0., 1.5], size=[160., 100.], cell_size=[1., 1.])
coverage = solver(scene, **grid, max_depth=0, precoding_vec=weights, tx_batch_size=1)
assert coverage.tx_names == ("west", "east")
east_sinr = coverage.transmitter_radio_map("sinr", "east")
reduced = coverage.with_tx_powers_dbm({"east": 20.})
print("Changed cells", int((coverage.cell_ind != reduced.cell_ind).sum()))
```

## Change the network on the same scene

Continue with the scene above. Move one site permanently, then try another array and mute the other site for just one solve.

```python
bvh = scene.bvh
scene.update_transmitters("east", positions=[48., 0., 10.])
panel = rt.PlanarArray(1, 4)
beams = {"west": weights[0], "east": torch.full((4,), 0.5)}
with scene.temporary_transmitters(["east", "west"], arrays=[panel, None],
                                  powers_dbm=[30., -torch.inf]):
    trial = solver(scene, **grid, max_depth=0, precoding_vec=beams,
                   output="coverage", tx_batch_size=16, cell_batch_size=4096)
assert scene.bvh is bvh
assert scene.get("west").power_dbm == 30.
print("Cells served by east", int((trial.cell_ind == trial.tx_names.index("east")).sum()))
```

- `set_transmitters(positions, ...)` replaces the entire registry in row order. Supply positions in metres with shape `[T, 3]`. Names default to `tx0`, `tx1`, etc. Matching names keep their objects. Omitted fields reset to defaults.
- `update_transmitters(names, ...)` changes only the supplied fields, in the order of the names. Omit names to update all sites. Use one scalar power in dBm or one per site. Positions, orientations (radians) and velocities (m/s) accept a shared three-vector or one row per site.
- `temporary_transmitters` restores membership, order and original configuration references on exit, including exceptions. Use `replace=True` with positions for a temporary deployment. Assign through the API. In-place edits to saved tensors and array objects persist.
- A site's `array` overrides `scene.tx_array` for radio maps. Reuse the same array object across like sites to batch them together. Use `arrays=[None]` to clear one override. Dense path and RCS solvers still require a common scene array. [PathSolver.solve_pairs](sparse-paths.md) accepts per-site arrays for selected links.

## Choose the output

| Option | Result | When to use it |
| --- | --- | --- |
| `output="full"` (default) | Per-TX path gains in scene order, with gradients | Optimize beams, inspect individual sites or sweep powers |
| `output="coverage"` | `CoverageMap` with serving `cell_ind`, `rss` and `interference` in watts, linear `sinr` | Run inference without storing all TX layers or an autograd graph |

`tx_batch_size` bounds concurrent sites. The default is all sites in each array group for full maps and 16 for coverage. For direct coverage (`max_depth=0`), `cell_batch_size` limits both the LoS queries and the power tile per active site to 4,096 cells by default. The solver merges the tile into per-cell accumulators before tracing the next tile. Reflections still need the whole grid and the sampled rays for the current batch. Full maps retain all layers and gradients can retain intermediates.

### Beams, interference and limits

- By default, `RadioMapSolver` and `trajectory_rss(scene, ...)` follow Sionna RT 2.2.1 and use equal in-phase weights of `1/sqrt(N)`. Each site counts its own N ports, including both polarizations. A four-element single-polarized array gains 6.02 dB at broadside and can have nulls off axis. A single port retains its element pattern.
- To reproduce earlier element-only maps and tracks, pass `precoding_vec="element"`. When sampling a full map with `trajectory_rss`, select the beam when solving the map.
- For matching port counts, use weights of shape `[antennas]` or `[transmitters, antennas]`, ordered by polarization then element. For different counts, map every TX name to its own vector. Element contributions combine coherently within each site. The solver uses explicit weights as supplied. Use unit norms to compare beams at fixed power.
- Each transmitter is an independent co-channel source. SINR includes every other transmitter and thermal noise, including interference from other batches. The solver does not model phase synchronization across sites or joint transmission.
- `cell_ind` chooses the highest RSS. `tx_association("path_gain")` ignores transmit powers. Both use -1 for uncovered cells and the first row for ties. To handle sites with no eligible samples on a full map, call `sample_positions(10, metric="rss", return_valid_counts=True)`. Empty rows contain NaN positions and -1 indices. The default two-result API raises for those sites.
- Full maps retain solve-time transmitter positions, powers and thermal noise. `with_tx_powers_dbm` returns a new view with shared path gains. Set a site's power to `-torch.inf` to mute it. For repeated placement or beam changes on planar maps, [prepare a sweep](network-api.md#retrace-only-the-sectors-that-changed). Recompute full maps after changing beams, placement, frequency or geometry.

## Choose a reflection model

For planar specular beams without transmission set `max_depth=1` or greater and `refraction=False`. This also applies to default multi-port beams in scenes with geometry. Dual-polarized beams require `reflection_model="jones"`. Use `los=False` to isolate the reflected component. Mesh maps support direct paths only. To combine reflected and transmitted paths, use the Jones model with `transmission=True` and `refraction=True`. See [propagation modes and diffuse scattering](transmission.md#combine-paths-on-one-grid).

| `reflection_model` | Reflected beam model | Gradients on reflected power |
| --- | --- | --- |
| `"scalar"` (default) | Single-polarized beams. The fused tracer applies scalar reflectivity evaluated at 45 degrees. | Beam weights and TX orientation |
| `"jones"` | Single or dual polarization. Carry the complex electric field through each bounce and evaluate the material at the actual incidence angle. | Beam weights, TX orientation and differentiable material parameters |

Both choices hold ray intersections and cell assignments fixed for differentiation. In Jones mode each ray starts with the element fields in the world polarization basis. The solver combines polarization components using the departure beam when measuring power. After applying the Jones matrix at every hit, rays crossing the grid contribute power to their cells. Independent rays add in power. With `precoding_vec="element"`, Jones mode averages the powers of the independent element polarizations. For compatibility, the scalar model with `refraction=True` and either a single port or `precoding_vec="element"` uses angle-dependent polarization-averaged reflection and warns that it omits refracted power.

```python
import torch
import sionna_rs.rt as rt

slab = rt.load_scene(rt.scenes.simple_reflector)
slab.tx_array = rt.PlanarArray(1, 2, polarization="VH")
slab.set_transmitters([[-.4, 0., .3]], powers_dbm=30.)
reflected = rt.RadioMapSolver()(
    slab, center=[.4, 0., .3], size=[.4, .4], cell_size=[.2, .2],
    max_depth=1, los=False, refraction=False, samples_per_tx=32_768,
    reflection_model="jones", precoding_vec=torch.tensor([1., 1j, -1j, 1.]) / 2,
)
assert reflected.path_gain.max() > 0
```

The [Sionna RT 2.2.1 fixture](../tools/fixtures/rt/polarized_specular.py) checks oblique incidence on a lossy dielectric for vertical, horizontal and complex dual-polarized beams. `pytest python/tests/rt/test_polarized_specular.py` also checks a two-bounce path and gradients. The [mobile network example](mobile-network.md) reuses a full Jones map along two tracks.

## Split sites across processes

Initialize the default PyTorch process group and pass `output="coverage", distributed=True` on every rank. For CUDA, set the current device from `LOCAL_RANK` before creating the scene. Use identical ordered transmitters, beams, geometry, grids, propagation settings and noise on each rank. The solver assigns row `i` to rank `i % world_size`. Three grid-sized reductions combine maximum RSS, lowest winning row and total interference. All ranks receive the same result. Keeping the winner separate preserves weak interferers. Each rank holds a copy of the scene.

```sh
python bench/rt/network.py --device cuda
torchrun --standalone --nproc-per-node=2 bench/rt/network.py --distributed --side 64
```

The first command compares 1,024 four-element sites over 128 × 128 cells on one GPU. The second uses two CPU processes with Gloo. Add `--device cuda` to the second command for two GPUs with NCCL. The benchmark runs a full reference on each device, then checks every serving row, RSS, interference and SINR. It measures warm runs including the reductions. GPU peak bytes are incremental PyTorch allocations above the loaded scene. The benchmark excludes driver memory and scene construction. Site placement is synthetic and intended to stress the solver.

## Choosing a batch size

An earlier 0.2.0rc1 RTX 3080 run used PyTorch 2.15.0+cu132, seed 42, 1,024 four-element sites at 3.5 GHz, 128 × 128 cells and LoS only. Each tile had 4,096 cells. The table gives incremental peak MiB and median milliseconds over five warm solves per mode. Both modes include computing serving metrics. Run `python bench/rt/network.py --device cuda --batch-size 128 --repeats 5` and vary the batch size to reproduce the sweep.

| Sites per batch | Full MiB | Coverage MiB | Full ms | Coverage ms |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 352.4 | 16.4 | 321.0 | 335.0 |
| 64 | 352.4 | 41.8 | 110.8 | 87.2 |
| 128 | 352.4 | 75.0 | 61.7 | 55.9 |
| 256 | 352.4 | 149.5 | 57.3 | 50.1 |

All serving indices matched, including uncovered cells. RSS, interference and SINR matched within `rtol=2e-5, atol=1e-14`. Smaller batches saved memory and incurred more launches. For this grid, 128 sites per batch used about half the memory of 256 with similar latency. Timings vary across runs. The two-process check used CPU Gloo. See [resident coverage](network-scaling.md#resident-coverage) for the separate moving-TX benchmark on one, two and four GPUs, including a four-rank NCCL run.

## Reproduce the checks

The committed three-site fixture comes from `python tools/fixtures/rt/multi_tx.py` with Sionna RT 2.2.1. It records 24 cells with varying powers at 3.5 GHz. The comparison allows 5% relative error because the reference estimates a cell average using 100,000 rays per transmitter and this implementation evaluates the cell center. The serving indices must match exactly. Run `pytest python/tests/rt/test_multi_tx.py python/tests/rt/test_precoding.py`.

For memory and latency, run `python bench/rt/multi_tx.py --device cuda`. The default case uses 32 sites, four elements per site and 128 × 128 cells. The report checks path gains against the unbatched result and measures incremental peak allocated PyTorch memory during inference. It excludes driver allocations, the prebuilt scene, gradient storage and derived metrics.

For an interactive example with four single-antenna sites, install the [viewer dependencies](visualization.md) and matplotlib. Run `python tools/multi_tx_scene.py`, then `rerun dist/examples/street.rrd`. The PNG compares direct-path service areas before and after reducing one site's power. The recording shows the original map and a separate path solve with up to one reflection. Each 2 m cube marks a sample where the strongest two nonzero signals differ by at most 3 dB. The five sampled heights are 3, 5, 7, 9 and 11 m. This threshold illustrates potential overlap. Actual handover also depends on mobility and network policy.

Open `dist/examples/east-rss.rrd` for the East site's received power in dBm, including cells served by other sites. Open `dist/examples/best-sinr.rrd` for the highest SINR across the four sites in dB. Both use the original 30 dBm per-site powers and include a legend.

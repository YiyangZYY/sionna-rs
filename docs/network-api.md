# Change a deployment without rebuilding the scene

Build from this checkout for `Network`. The 0.2.0rc1 wheels predate this API.
The examples run on CPU. Use `device="cuda"` with a CUDA build to use one GPU.

See [power changes and mobility](network-scaling.md#power-changes-and-mobility) for measurements with 10,000 transmitters and 100,000 users.

## Deploy sectors and compare a shutdown

```python
import sionna_rs as sn

net = sn.Network(frequency=3.5e9, bandwidth=20e6)
net.add_sites([[-35., 0., 15.], [35., 0., 15.]], names=["west", "east"],
              sectors=3, power_dbm=30., downtilt_deg=6.)
assert net.scene.validate() == []
print(net.sites["east"].names)  # ('east/0', 'east/1', 'east/2')

grid = dict(size=[160., 120.], cell_size=[2., 2.], memory_budget="32MiB")
print(net.estimate(**grid))
sweep = net.prepare(editable=["west"], **grid)
before = sweep.solve()
boost = sweep.solve({"west/0": 33.})
shutdown = sweep.solve({"west": -float("inf")})
print(shutdown.explain([0., 0., 1.5]))
print(sweep.gain_bytes)  # 3 sectors × 80 × 60 cells × 4 bytes
```

A site groups co-located co-channel transmitters. One sector keeps the site
name. Multiple sectors get zero-based suffixes and equal azimuth spacing.
Power is dBm **per sector**. Azimuth starts at +X and increases toward +Y.
Positive downtilt points down. Both angles use degrees in this API.
The lower-level `Scene` API takes orientations in radians.

Supply one shared `arrays=` object or a list with one array per site.
Without an override, the scene array takes precedence. When neither is set,
a single sector uses one isotropic element and a multi-sector site uses
one TR 38.901 element per sector. The [beam defaults](multi-tx.md) also
apply to coverage and mobility.

To reuse an existing scene, call `sn.Network.from_scene(scene)` or pass an
XML filename to `from_scene`. Existing transmitters start as individual
sites. Add new sites through the network to keep the grouping current.
After directly replacing the scene registry, wrap the scene again.
`net.scene.validate()` reports missing arrays, nonfinite device coordinates,
suspicious orientation units, invalid powers and thermal noise. It does
not check building penetration or antenna placement.

```python
net.sites["east"].power_dbm += 3
net.sites["west"].update(position=[-32., 0., 16.], azimuth_deg=15., downtilt_deg=8.)
net.sectors["east/0"].power_dbm = 28.
updated = net.coverage(**grid)
```

Use `net.load_sites("sites.csv", sectors=3)` for a CSV in local Cartesian
metres. The last two columns are optional. Import validates all rows
before adding any site.

```csv
name,x,y,z,power_dbm,azimuth_deg,downtilt_deg
north,0,45,15,30,90,5
south,0,-45,15,30,270,5
```

## Choose what to keep

- `net.coverage(**grid)` traces the current deployment once. The default is direct paths only. The result stores serving indices, RSS, aggregate interference and SINR.
- `net.prepare(editable, **grid)` freezes a planar experiment. It retains gain layers for the selected sectors plus a best-server summary of all fixed sectors. Each `solve` starts with the original powers. Muting the winner exposes the next strongest signal. All other powers still count as interference. Rebuild the sweep after changing scene geometry, antenna arrays, frequency, noise, the measurement grid or a fixed site. Replaying a sweep never changes the live scene.
- Use [full maps](multi-tx.md) to inspect individual interferers or compute gradients. Use [selected path pairs](sparse-paths.md) to obtain channels for named links.

For the optional `memory_budget`, specify a planar `size` with `max_depth=0`.
Use a positive byte count or an integer followed by KiB, MiB or GiB.
`net.estimate` describes a single coverage solve. It reports bytes for a
full gain tensor separately from an estimate for coverage with tiled
queries. A sweep also reserves space for its selected gain layers and a
scratch batch. Explicit batch sizes take precedence. The estimate includes
grid state, TX metadata and per-ray temporaries. Leave headroom for the
scene, BVH, allocator reservations, driver and other processes. This is a
planning estimate and cannot guarantee that a particular allocation succeeds.

## Retrace only the sectors that changed

Use site or sector names to change a planar sweep. The prepared experiment
above still has the original east and west sites after the live scene edits.

```python
trial = sweep.solve(
    {"west/1": 28.},
    positions={"west": [-32., 0., 16.]},
    azimuth_deg={"west": 15.},
    downtilt_deg={"west/0": 8.},
)
print(trial.explain([0., 0., 1.5]))
```

Site azimuth sets the bearing of sector zero and spaces the other sectors
equally. A sector angle applies to just that antenna. Power-only changes
reuse cached gains. The first time you use a new position, angle or beam, the solver
retraces that sector on the original BVH with the prepared propagation settings. The
solver reuses the remaining gain layers and the aggregate interference
from fixed sites. Each trial starts from the prepared snapshot. Include
all desired changes in one call.

### Repeat a deployment with different powers

Keep the same sweep and repeat the pose and beam settings in every call.
Matching sectors reuse their path gains. Power, interference and serving
indices are evaluated again. Omitted overrides revert to the prepared state.

```python
edit = dict(positions={"west": [-32., 0., 16.]}, azimuth_deg={"west": 15.})
trial = sweep.solve({"west/1": 28.}, **edit)
boosted = sweep.solve({"west/1": 33.}, **edit)
print(sweep.edit_cache_bytes)  # additional retained gain storage
sweep.clear_edit_cache()       # keep the prepared baseline
```

Each sweep retains up to 512 recently used sector gain layers on the grid
device, with a default limit of 64 MiB. An explicit `memory_budget` also
caps storage at the space left by the direct coverage estimate. The cache
holds whole layers. `sweep.gain_bytes` counts the original editable layers
separately. Set `edit_cache_bytes` in `net.prepare` to a byte limit, or to
zero for a sequence of unique edits. On CUDA each lookup copies the
sector pose and any explicit beam to the host to compare their values.

### Override antenna weights

For a beam override, supply a vector with one weight per antenna port.
Here the second port lags the first by a quarter cycle.

```python
import torch
from sionna_rs import rt

pair = sn.Network()
pair.add_sites([[-20., 0., 10.], [20., 0., 10.]], names=["a", "b"],
               arrays=rt.PlanarArray(1, 2))
steering = pair.prepare("a", **grid)
steered = steering.solve(beams={"a": torch.tensor([1., -1j]) / 2**.5})
```

To include reflected paths, prepare the sweep with the same propagation
options as a fresh `net.coverage` call. This trial retraces the western
sector, reuses the eastern sector and keeps the original measurement plane.

```python
from sionna_rs import Network, rt

street = Network.from_scene(rt.scenes.simple_street_canyon)
street.add_sites([[-21., 2., 10.], [10., 2., 12.]], names=["west", "east"],
                 arrays=rt.PlanarArray(1, 2, pattern="tr38901"))
experiment = street.prepare(
    "west", center=[0., 0., 1.5], size=[36., 24.], cell_size=[2., 2.],
    max_depth=1, samples_per_tx=4096, reflection_model="jones", refraction=False,
)
moved = experiment.solve(positions={"west": [-18., -3., 9.]}, downtilt_deg={"west": 8.})
```

To trace thin-slab transmission without reflections, pass `transmission=True`,
`refraction=True` and `specular_reflection=False` when preparing the sweep.
To include both branches, set `specular_reflection=True` and
`reflection_model="jones"` alongside the transmission flags. For diffuse
scattering, use `diffuse_reflection=True` with the Jones model. The sweep
reuses the original seed for each changed sector.

Sampled propagation uses the full grid for each batch of changed sectors.
Use `tx_batch_size` to limit the number of simultaneous layers. Direct
visibility keeps its tiled fast path. See the [mixed propagation benchmark](network-scaling.md#selective-updates-with-mixed-propagation) for CPU and CUDA timings.

The snapshot retains the prepared geometry index, grid, material parameters
and antenna settings. Prepare a new sweep to incorporate live scene edits.
Avoid in-place writes to BVH buffers. The sweep checks PyTorch tensor
versions before retracing and copies unversioned inference buffers.
Leave custom antenna pattern functions and their captured state unchanged
while using a snapshot.

## Plot changes on existing axes

Continue with the frozen maps above. Install the optional plotting dependencies
as described in [visualization](visualization.md).

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
before.plot("sinr", ax=axes[0])
boost.plot_diff(before, "sinr", ax=axes[1])
shutdown.plot_outage(-50., "rss", ax=axes[2])
for ax, title in zip(axes, ["Baseline", "West sector +3 dB", "West offline"]):
    ax.set_title(title)
fig.savefig("sector-changes.png", dpi=150)
```

![Baseline SINR, the change in SINR after boosting one sector, and cells below −50 dBm after shutting down the west site](sector-changes.png)

In this example the boost improves SINR near the west sector and increases
interference for some users served by the east site. After shutdown,
18.6% of the 4,800 cells fall below −50 dBm. This threshold illustrates
the plotting API and depends on the chosen deployment.

## Simulate moving users with bounded link tiles

```python
import torch

tracks = torch.zeros(8, 100, 3)
tracks[..., 0] = torch.linspace(-45., 45., 8)[:, None]
tracks[..., 1] = torch.linspace(-25., 25., 100)
tracks[..., 2] = 1.5
result = net.simulate(tracks, trigger_steps=2, hysteresis_db=3.,
                      tx_batch_size=128, point_batch_size=4096)
print(result.handover.sum().item(), result.load.shape)
```

`simulate` evaluates direct paths for all transmitter–user pairs at each
time step. It retains per-user and per-transmitter histories, plus a bounded
link tile and per-user handover state. The compute cost still scales with
steps × users × transmitters. During a delayed handover, the challenger
contributes interference until it becomes the serving sector. Airtime
allocation accounts for all users across tile boundaries.

The result uses the [SYS mobility model](mobile-network.md). Columns of
`result.load` and `result.user_count` follow `list(net.sectors)`. Optional
`powers_dbm` has shape `[TX]` or `[steps, TX]` in that order. Optional
`demand_bps` has shape `[steps, users]`. For long runs, [iterate over time blocks](mobile-network.md#process-a-long-route-in-time-blocks)
with `net.iter_simulate` to bound history storage. For individual link powers or
sampling a full reflected map, use `rt.trajectory_rss`.

## Refine sampling independently for each transmitter

```python
import sionna_rs.rt as rt

net = rt.Network.from_scene(rt.scenes.simple_reflector)
net.add_sites([[0., 0., 1.], [4., 0., 3.]], names=["near", "far"])
result = net.adaptive_coverage(
    center=[0., 0., .5], size=[4., 4.], cell_size=[2., 2.],
    initial_samples=64, max_samples=1024, rtol=.4,
)
for name in net.sectors:
    print(name, result.samples_per_tx[name], result.launched[name],
          result.relative_change[name], result.converged[name])
print(result.coverage.rss)
```

The example uses a deliberately loose threshold to show different stopping
points. The default is one Jones reflection and a tolerance of 0.05.
For each sector, the solver doubles the Fibonacci lattice up to
`max_samples`. It divides the sum of absolute gain changes over the grid
by the larger of the two summed gains. Direct and [diffracted](diffraction.md)
power are evaluated once and excluded from that comparison. Two empty
sampled maps leave the change infinite and the sector unresolved.

The final lattice replaces the preceding one. `samples_per_tx` records
the final size and `launched` counts all primary rays across attempts.
A sector reaching the cap may still have `converged=False`. Inspect these
flags and compare sensitive cells against a finer fixed run. The metric
summarizes the whole grid and can miss a local error or a weak path.
Refinement can cost more than one fixed solve at the cap. This API supports
single-device planar coverage with bounded TX batches and no gradients.

### Example sampling cost

Run `python bench/rt/adaptive_coverage.py` on CPU. Eight transmitters in
the street canyon illuminate 60 cells with direct paths and one Jones
reflection. The fixed comparison uses 65,536 primary rays per transmitter
(524,288 total). Adaptive runs start at 1,024 rays and cap each lattice
at 65,536. The table compares the final maps with that fixed run, using
the sum of absolute differences divided by the sum of reference values.

| Tolerance | Sectors meeting tolerance | Total rays | RSS difference | Interference difference | Cells changing server |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.20 | 8/8 | 208,896 | 0.394% | 0.956% | 1 |
| 0.10 | 8/8 | 425,984 | 0.274% | 0.284% | 3 |
| 0.05 | 6/8 | 679,936 | 0.086% | 0.053% | 2 |

The fixed run is itself a sampled estimate. Here a tighter threshold
reduced aggregate differences, while individual server decisions varied.

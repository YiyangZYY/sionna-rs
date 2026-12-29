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
net.sites["west"].update(position=[-32., 0., 16.], downtilt_deg=8.)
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
- `net.prepare(editable, **grid)` freezes a planar experiment. It retains gain layers for the selected sectors plus a best-server summary of all fixed sectors. Each `solve` starts with the original powers. Muting the winner exposes the next strongest signal. All other powers still count as interference. Changing position, tilt, beam, frequency, noise or a fixed site requires a new sweep. Replaying a sweep never changes the live scene.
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
`demand_bps` has shape `[steps, users]`. For individual link powers or
sampling a full reflected map, use `rt.trajectory_rss`.

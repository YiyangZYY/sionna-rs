# Moving users, handovers and cell load

Run `python tools/mobile_network.py` with the [plot extra](visualization.md). It saves `dist/examples/mobility.png`. Two users travel through a street at 5 m/s in opposite directions. The plot combines a strongest-site map, received power along the eastbound route, and the airtime used at each site. The simulation uses 3.5 GHz, 20 MHz, dual-polarized antennas and up to two specular reflections. One user's requested rate drops from 30 to 5 Mbit/s between 8 and 16 seconds.

The coverage boundary and the handover marker can be metres apart. The boundary follows instantaneous received power. The user stays with the current transmitter until the same challenger exceeds it by more than 3 dB for three consecutive samples. The example samples every 0.2 seconds.

## Start with direct paths

```python
import torch
import sionna_rs.rt as rt
from sionna_rs.sys import simulate_mobility

scene = rt.load_scene(rt.scenes.simple_street_canyon)
scene.tx_array = rt.PlanarArray(1, 1)
scene.bandwidth = 20e6
scene.set_transmitters([[-42., 0., 10.], [42., 0., 10.]],
                       names=["west", "east"], powers_dbm=30.)

x = torch.linspace(-65., 65., 131)
tracks = torch.stack((x, torch.full_like(x, 4.), torch.full_like(x, 1.5)), -1)[:, None, :]
power = torch.full((len(x), 2), 30.)
power[100:, 0] = -torch.inf
links = rt.trajectory_rss(scene, tracks, powers_dbm=power, point_batch_size=64)
result = simulate_mobility(
    links, bandwidth_hz=scene.bandwidth, noise_power_w=scene.thermal_noise_power,
    hysteresis_db=3., trigger_steps=3, min_rss_dbm=-95.,
)
print("Handover steps", result.handover[:, 0].nonzero().flatten().tolist())
print("Attached users per site at the last step", result.user_count[-1].tolist())
```

Tracks are world coordinates in metres with shape `[steps, users, 3]`. Provide equally spaced samples and keep user identities fixed. `trajectory_rss` returns received power in watts with shape `[steps, users, TX]`. Site order follows the scene or the full map's `tx_names`. The optional `powers_dbm` replaces all site powers for the run. Supply `[TX]` or `[steps, TX]`. Muting a site with `-torch.inf` removes its signal and interference. The scene, receiver registry and BVH remain unchanged.

## Process a long route in time blocks

Use `Network.iter_simulate` for direct paths with bounded history storage. This example reuses the scene, tracks and power schedule above. It counts handovers and records peak airtime while consuming each block. The trigger can start in one block and complete in another.

```python
net = rt.Network(scene)
switches = torch.zeros(tracks.shape[1], dtype=torch.long, device=scene.device)
peak = torch.zeros(len(net.sectors), dtype=scene.dtype, device=scene.device)
for block in net.iter_simulate(
    tracks, chunk_size=32, powers_dbm=power, tx_batch_size=128, point_batch_size=4096,
    hysteresis_db=3., trigger_steps=3, min_rss_dbm=-95.,
):
    switches += block.handover.sum(0)
    peak = torch.maximum(peak, block.load.amax(0))
print("Handovers per user", switches.tolist())
print("Peak airtime per sector", peak.tolist())
```

Each `MobilityResult` contains up to `chunk_size` consecutive steps (default 128). For 131 steps and a block size of 32 the last block contains three steps. A switch on its first step is counted against the preceding block's final serving site. Reattachment after an outage is excluded. To get global step indices, add the total number of steps already consumed to the block's local indices.

The iterator keeps the serving site, challenger and trigger counter for each user. It stores per-user and per-sector histories for the current block, so history storage scales with `chunk_size × (users + sectors)`. `tx_batch_size` and `point_batch_size` separately limit the direct-link calculation at each step. Use `net.simulate(tracks, **options)` to return the full history in one result. Both interfaces run without gradients.

The caller still supplies all input samples. For a GPU scene you can keep the track tensor, time-varying powers and optional `demand_bps` tensor on the CPU. The iterator moves slices to the scene device as needed. Shapes are checked at the start of iteration and invalid values raise an error when their block is reached. Keep inputs and the scene fixed during iteration. Retaining every output block also retains the full history.

## Choose a propagation source

| Source for `rt.trajectory_rss` | Computation |
| --- | --- |
| `Scene` | Direct ray to each 3D position, with occlusion. Supply `precoding_vec` here for [per-site beams](multi-tx.md). Position derivatives apply within a fixed visibility region. |
| Full `PlanarRadioMap` | Look up each containing cell on the original rotated plane. Reuse its path gains including any reflections and precoding. Position selection is discrete. |

The grid includes the lower edges of cells and excludes the upper edges. Points off the plane or beyond its extent produce zero power. The map uses a small tolerance for floating-point rotation error. Height-changing routes need direct queries or appropriate maps at each height. The serving-only `CoverageMap` omits the competing links required for handovers. `tx_batch_size` and `point_batch_size` bound temporary work. The returned tensor still stores every link.

To include reflections, use the same scene and tracks as above and solve the plane once. Keep the simulation bandwidth consistent with the map's solve-time noise.

```python
scene.tx_array = rt.PlanarArray(1, 1, polarization="VH")
grid = rt.RadioMapSolver()(
    scene, center=[0., 0., 1.5], size=[152., 88.], cell_size=[2., 2.],
    precoding_vec=torch.tensor([1., 1j]) / 2**.5,
    reflection_model="jones", refraction=False, max_depth=2, samples_per_tx=65_536,
)
links = rt.trajectory_rss(grid, tracks, powers_dbm=power)
demand = torch.full(links.shape[:2], 30e6)
demand[40:80] = 5e6
result = simulate_mobility(
    links, noise_power_w=grid.thermal_noise_power, bandwidth_hz=scene.bandwidth,
    hysteresis_db=3., trigger_steps=3, demand_bps=demand,
)
print("Peak airtime fraction by site", result.load.amax(0).tolist())
```

## Interpret the histories

- `serving` picks the strongest positive signal meeting the receive floor on initial attachment. Ties favor the lowest row on attachment and the incumbent on subsequent steps. The default floor is −∞ dBm, hysteresis is 0 dB and the trigger takes one sample. Losing the serving site forces immediate reselection. An outage gives −1. Only a direct change between two connected sites sets `handover`.
- Per user, `rss` is the serving signal in watts, `interference` sums all other sites in watts and `sinr` is linear. During outage all received power counts as interference and the serving signal is zero. Each transmitting site interferes regardless of its traffic load. Beamforming is coherent within a site. Inter-site powers add independently.
- `user_count` counts attached users per site. Users with positive demand share airtime equally. With no demand tensor every attached user has a full buffer. A user's rate is bounded by its requested bits/s and its share of `bandwidth_hz * log2(1 + sinr)`. Unused airtime stays idle. `load` sums actual `airtime` per site. Both airtime and load are resource fractions.
- `rate_bps` is an idealized Shannon estimate. This model omits queues, handover interruption, retransmissions, Doppler and small-scale fading. The separate `simulate_slots` block models scheduled PHY transmissions. Association and trigger decisions are discrete. Gradients through continuous link metrics hold those decisions fixed.

The three-site Sionna RT 2.2.1 fixture checks static power, serving indices and SINR. Explicit time sequences check the local handover and load policies, including switches at block boundaries. Run `pytest python/tests/rt/test_trajectory.py python/tests/rt/test_mobility_chunks.py python/tests/sys/test_mobility.py`.

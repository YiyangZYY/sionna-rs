# 10,000 transmitters on one GPU

On one RTX 3080, the [street benchmark](../bench/rt/network.py) evaluated 10,000 four-element transmitters over 512 × 512 cells in **5.06 s** with **76.7 MiB** of incremental peak PyTorch allocation. The solver tested 2,621,440,000 transmitter–cell pairs per solve. Every serving index agreed with a reference that retained all transmitters over one strip at a time.

These are synthetic line-of-sight (LoS) inference measurements. All sites transmit on the same channel. They measure computational capacity only. The street is 128 m across, so this placement is far denser than a real deployment. See [power changes and mobility](#power-changes-and-mobility) for the separate user-track benchmark. For a separate 10,000-site check with specular reflection, transmission and diffuse scattering, see [mixed propagation on a city mesh](#mixed-propagation-on-a-city-mesh). Neither benchmark includes gradients or multi-GPU execution.

## Run a large coverage map

Build from this checkout in a fresh environment. The published 0.2.0rc1 wheels predate the cell-wise reduction. Start with 128 sites per batch and 4,096 cells per tile on a 10 GiB GPU. For example, with four ports per site and one shared beam, run

```python
import torch
import sionna_rs.rt as rt

scene = rt.load_scene(rt.scenes.simple_street_canyon, device="cuda")
scene.frequency = 3.5e9
scene.tx_array = rt.PlanarArray(1, 4, device=scene.device)
points = torch.rand(10_000, 3, generator=torch.Generator().manual_seed(42))
positions = points * torch.tensor([116., 14., 8.]) + torch.tensor([-58., -7., 6.])
scene.set_transmitters(positions, powers_dbm=30.)
solver = rt.RadioMapSolver()
options = dict(center=[0., 0., 1.5], size=[128., 128.], cell_size=[0.25, 0.25],
               max_depth=0, precoding_vec=torch.full((4,), 0.5, device=scene.device),
               output="coverage", tx_batch_size=128, cell_batch_size=4096)
coverage = solver(scene, **options)
print(coverage.cell_ind.shape, (coverage.cell_ind >= 0).sum().item())
```

To run another deployment on the same geometry, call `scene.update_transmitters("tx0", powers_dbm=-torch.inf)` and repeat `solver(scene, **options)`. Use [temporary changes](multi-tx.md#change-the-network-on-the-same-scene) for automatic rollback.

The solver keeps the best global row, its power and the sum of other powers for each cell. It reuses rotations across tiles and discards per-site gain and RSS values after merging each tile. Equal powers favor the lowest scene row. Total interference excludes the winner before summation, preserving very weak interferers. The default direct coverage tile has at most 16 sites and 4,096 cells.

For float32, a single 10,000 × 512 × 512 gain tensor would take 9.77 GiB. One 128 × 4,096 gain tile takes 2 MiB and the three persistent accumulators take 4 MiB. Directions, steering, other temporaries and outputs account for additional memory. Full maps retain every layer. Reflected rays can hit any cell and still require a complete grid per active transmitter.

## Power changes and mobility

The [network changes benchmark](../bench/rt/network_changes.py) uses the same
synthetic street and placement, with a normalized four-port beam. It measures
power changes, site relocation and mobility on a shared RTX 3080 with PyTorch 2.15.0+cu132,
the packaged `sm_86` kernels and this checkout's Python code.

```bash
python bench/rt/network_changes.py --device cuda --sites 10000 --users 100000 --repeats 3
```

| Operation | Time | Incremental peak PyTorch allocation |
| --- | ---: | ---: |
| Prepare two adjustable sites on a 128 × 128 grid, once | 482 ms | 69.2 MiB |
| Trace all 10,000 sites after muting site0 and raising site1 to 36 dBm | 575 ms | 69.1 MiB |
| Replay the same power changes from the prepared snapshot | 3.91 ms | 0.71 MiB |
| Trace all 10,000 sites after moving site1 and setting its azimuth to 45° | 570 ms | 69.1 MiB |
| Retrace site1 alone and combine with the prepared snapshot | 9.00 ms | 8.89 MiB |
| Simulate 100,000 users across two positions each, all sites active | 4.71 s | 81.7 MiB |

Repeated operations report the median of three synchronized calls. Timing
varies with device load. The power sweep caches 128 KiB of gain layers
plus an aggregate background and grid metadata. Replay time excludes
preparation. The relocation trial uses the original powers and moves
site1 to (15, 1, 10) metres. Retracing one site took about 1/63 of the
full solve time after preparation. The
benchmark checks all serving indices and compares RSS, interference and
SINR across all 16,384 cells against a fresh solve.

The mobility run moves every user two metres along X, evaluates two billion
direct links, and keeps the incumbent for a two-step trigger. All 100,000
users were attached at both steps. It checks the attachment totals and
compares the first 32 users against dense RSS from all 10,000 transmitters.
The [smaller regression tests](../python/tests/rt/test_network_api.py) cover
completed handovers, outages, rates and global load.

## Selective updates with mixed propagation

The [mixed coverage benchmark](../bench/rt/mixed_coverage.py) moves one
of eight transmitters and changes its bearing. It traces direct paths,
specular reflection, thin-slab transmission and diffuse scattering on a
48 × 20 grid. The synthetic street uses the same dielectric on every object,
dual-polarized two-element panels, 4,096 launch samples per TX, two
interactions and seed 42. Vary `--batch` to control the maximum number
of transmitters processed together. These settings test solver consistency.
Check sampling convergence for physical studies.

```bash
python bench/rt/mixed_coverage.py --device cpu
python bench/rt/mixed_coverage.py --device cuda --batch 2
python bench/rt/mixed_coverage.py --device cuda --batch 8
```

| Device | TX batch | Prepare once | Full solve | Retrace one site |
| --- | ---: | ---: | ---: | ---: |
| CPU, four threads | 2 | 283 ms | 263 ms | 41 ms |
| CPU, four threads | 8 | 145 ms | 114 ms | 37 ms |
| Shared RTX 3080 | 2 | 236 ms | 188 ms | 49 ms |
| Shared RTX 3080 | 8 | 99 ms | 50 ms | 47 ms |

Times use PyTorch 2.15.0 and the median of three warm updates after
preparation. Both devices checked serving rows, positions, RSS,
interference and SINR against their own full solves for all 960 cells.
When the entire deployment fits in one GPU batch, updating one site
saves little time in this example.

### Repeating a position and bearing

For a repeated edit, the [prepared sweep](network-api.md#repeat-a-deployment-with-different-powers)
can reuse a sector's path gain. Run the same street benchmark with
`--batch 8 --repeats 7`. The benchmark clears the edit cache before each
retrace outside the timed interval, then times the identical edit with
a populated cache. It checks both answers against a fresh solve.

| Device | Full solve | One uncached edit | Repeated edit | Retained gain |
| --- | ---: | ---: | ---: | ---: |
| CPU, four threads | 183.14 ms | 49.60 ms | 0.22 ms | 3,840 bytes |
| Shared RTX 3080 | 67.82 ms | 57.95 ms | 2.48 ms | 3,840 bytes |

These are medians from a separate run on a shared machine. The repeated
case avoids tracing that sector. It still merges all powers and computes
the final coverage. A new position or beam requires another solve.

### Batching surface interactions

A separate test alternated the original transport from `907822d` with
the batched implementation from `3444f53` in the same process. It used
the initial positions, eight TXs per batch and one warm-up per version.
The medians of four synchronized full solves were 483 ms and 164 ms on
CPU, and 743 ms and 56.6 ms on the shared RTX 3080. Each run checked
serving rows, RSS, interference and SINR against the original transport.
These timings apply to this street and ray budget.

Transmitters sharing an array now launch rays together. Each ray carries
its source index through the traversal. Each TX keeps its own random
generator, so moving another TX or changing batch size preserves its
diffuse samples on the same device. The solver limits a launch to
65,536 primary rays and bounds the steering calculation to about
2²⁰ ray-element pairs. A large lattice can fill a launch with one TX.
With standard Lambertian materials and transmission plus reflection or
scattering, inference shares one Fresnel evaluation across branches.
Custom materials and gradient calculations use the individual material
methods. In float32 CUDA inference with transmission and Lambertian
scattering, a fused kernel rotates the polarizations and scales each
field after the slab solve. It supports one or two incident polarizations.

Run `python bench/rt/lambertian.py` to check 65,536 dual-polarized fields
against the tensor implementation. On a shared RTX 3080, the synchronized
medians of 101 alternating calls after five warmups were 6.09 ms for
PyTorch and 0.326 ms for the fused kernel. This isolates field transfer
and excludes Fresnel coefficients, traversal and coverage accumulation.

## Mixed propagation on a city mesh

The [urban benchmark](../bench/rt/urban_coverage.py) loads the Sionna RT
2.2.1 Munich XML and its meshes (38,936 triangles). Supply `--scene` with
a local path to `munich.xml` if you have no `refCode` checkout. It merges
shapes by material, sets the scattering coefficient to 0.35, and places a
synthetic grid of 30 dBm transmitters 8 m above the first surface seen
from above. Each TX uses two dual-polarized TR 38.901 elements. The
measurement region includes indoor cells. This is a numerical consistency
test with synthetic deployments.

```bash
python bench/rt/urban_coverage.py --sites 100
python bench/rt/urban_coverage.py --sites 1000 --device cuda
python bench/rt/urban_coverage.py --sites 10000 --batch 64 --reference-batch 48 --device cuda
```

The 64 × 64 grid has 10 m cells at 1.5 m. Each site launches 1,024 rays
at 3.5 GHz with seed 42. The model includes direct power and one hit
from each of the specular, transmission and diffuse branches. The test
uses batches of 16 for streaming and seven for full maps at 100 and
1,000 TXs. At 10,000 TXs those batches contain 64 and 48 sites. It compares the serving index exactly and serving power,
interference and SINR with `rtol=2e-5` and zero absolute tolerance.
Each row times one streaming solve, excluding scene preparation and the
full reference. Peak memory counts additional live PyTorch GPU allocations
during streaming, excluding the loaded scene, driver and allocator reserves.
Timing includes the first calls to the solver on a shared machine.
Compare absolute times only for the listed batch sizes and hardware.

| Device | TXs | Time | GPU peak increment | Cells with nonzero RSS |
| --- | ---: | ---: | ---: | ---: |
| CPU, four threads | 100 | 0.30 s | — | 3,272 |
| CPU, four threads | 1,000 | 3.64 s | — | 4,067 |
| CPU, four threads | 10,000 | 23.51 s | — | 4,091 |
| Shared RTX 3080 | 100 | 1.02 s | 16.89 MiB | 3,258 |
| Shared RTX 3080 | 1,000 | 2.84 s | 17.16 MiB | 4,062 |
| Shared RTX 3080 | 10,000 | 6.23 s | 43.67 MiB | 4,090 |

All six comparisons passed on their respective devices with PyTorch 2.15.0.
The 10,000-TX solve launches 10,240,000 primary rays and the full reference
stores 40,960,000 site-cell gains. These checks establish agreement between
the two reductions at a fixed sample count and one surface interaction.

The CPU and CUDA generators produce different diffuse directions at the
same seed. At 100 TXs, 156 cells differed in zero versus nonzero power.
The two devices agreed on that classification in all 4,096 cells when
we disabled diffuse scattering, and again when we supplied the same CPU
hemisphere samples to both. For comparisons across devices or predictions
near a threshold, check multiple seeds and increase the ray budget.
See [per-sector refinement](network-api.md#refine-sampling-independently-for-each-transmitter)
for a way to inspect sampling changes.

### Multiple interactions per ray

Keep the same synthetic deployment and raise the depth limit. Each
surface can generate reflected, transmitted and diffuse rays. For each
row below, all 4,096 serving indices matched the full map on the same
device. RSS, interference and SINR passed the same elementwise tolerance
as the one-hit check. This tests the streaming reduction. It does not
establish sampling convergence or include [diffracted paths](diffraction.md).

```bash
python bench/rt/urban_coverage.py --sites 10000 --depth 2 --batch 64 --reference-batch 48
python bench/rt/urban_coverage.py --sites 10000 --depth 3 --batch 64 --reference-batch 48 --device cuda
```

The GPU rows use the fused projection kernel. Depth one was rerun to
provide a baseline with the same kernel. Times are single observations
on a shared machine.

| Device | Depth limit | Streaming time | GPU peak increment | Cells with nonzero RSS |
| --- | ---: | ---: | ---: | ---: |
| CPU, four threads | 2 | 54.82 s | — | 4,096 |
| CPU, four threads | 3 | 115.53 s | — | 4,096 |
| Shared RTX 3080 | 1 | 4.62 s | 43.67 MiB | 4,090 |
| Shared RTX 3080 | 2 | 10.03 s | 43.67 MiB | 4,095 |
| Shared RTX 3080 | 3 | 32.99 s | 43.67 MiB | 4,096 |

### Compare native and tensor scattering

To check the CUDA Lambertian field kernel against the original PyTorch
calculation, keep native scattering in the streamed solve and disable
it for the dense reference. The benchmark counts rays entering the
kernel and fails if none reach it.

```bash
python bench/rt/urban_coverage.py --device cuda --sites 10000 --depth 3 \
    --batch 64 --reference-batch 48 --tensor-diffuse-reference
```

In this run the native kernel processed 39,056,904 ray hits across all
branches and depths. The streamed solve took 28.86 s and added 43.56 MiB
of peak PyTorch allocation. All 4,096 serving indices matched. RSS,
interference and SINR passed `rtol=2e-5, atol=0`. The two solves share
the same scene, launch lattice, slab coefficients and projection kernel.
Timing varies with other work on the GPU.

### Planar projection on CUDA

For float32 inference the CUDA kernel checks whether a ray crosses the
grid before its next hit and returns a flat transmitter and cell index
with the incidence-weighted power. PyTorch accumulates these contributions.
Gradient-enabled execution and float64 keep the tensor implementation.

Run `python bench/rt/planar_projection.py` to isolate projection and
accumulation. The benchmark alternates both implementations, synchronizes
the GPU, excludes five warmups and checks every output cell. With 65,536
rays, 64 TXs and 64 × 64 cells on the RTX 3080, median times over 101
repetitions were 644.6 µs for the tensor path and 123.8 µs for the fused
path. This measurement excludes traversal, material evaluation and
coverage reduction.

## Memory over longer tracks

The [time block benchmark](../bench/rt/long_tracks.py) keeps positions on the
CPU. Each user moves ten metres along X. A switch requires three consecutive
wins. After warming up one time step, each run consumes every block once
and discards it after counting handovers and attachments. Times include
host-to-device transfers for positions and exclude reference checks.

```bash
python bench/rt/long_tracks.py --device cuda --sites 128 --users 4096 --steps 128 --chunk-size 16
python bench/rt/long_tracks.py --device cuda --sites 128 --users 4096 --steps 1024 --chunk-size 16
python bench/rt/long_tracks.py --device cuda --sites 10000 --users 100000 --steps 12 --chunk-size 3
```

| Sites | Users | Steps | Steps per block | Time | Peak extra PyTorch allocation | Handovers |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 4,096 | 128 | 16 | 0.30 s | 74.9 MiB | 5,082 |
| 128 | 4,096 | 1,024 | 16 | 2.71 s | 74.9 MiB | 5,195 |
| 10,000 | 100,000 | 12 | 3 | 28.54 s | 95.7 MiB | 175,398 |

At a fixed block size the first two runs used the same peak GPU allocation.
Their sampling intervals differ, so a three-step trigger covers different
distances. Input memory on the host still scales with trajectory length.
The 12-step case evaluated 12 billion direct links and counted 1,200,000
attached user-steps. The 1,024-step case used the smaller network.
The benchmark separately replays 32 users with every transmitter and
compares each output field against dense RT and SYS results for that subset.
This check covers the smaller group's load and rates. It does not verify
every individual user in the large runs.

## Measurements

One shared NVIDIA GeForce RTX 3080 (10 GiB), driver 617.24, CPython 3.12, PyTorch 2.15.0+cu132, float32, four CPU threads, seed 42, 3.5 GHz, 30 dBm per transmitter. These runs used this revision's Python implementation with the 0.2.0rc1 `sm_86` native extension and packaged kernels. Each time is a median of five synchronized warm solves including serving metrics. Setup measures one call to `set_transmitters`. Peak memory is the increase in allocated PyTorch bytes over the loaded scene, excluding driver memory and cached reservations. The GPU was shared, so timing varies.

| Sites | Grid | TX batch | Setup ms | Reference ms | Coverage ms | Reference MiB | Coverage MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 128² | 128 | 91.8 | 103.6 | 108.3 | 352.4 | 69.0 |
| 4,096 | 128² | 128 | 104.4 | 153.4 | 182.2 | 736.4 | 69.0 |
| 10,000 | 128² | 16 | 148.3 | 2,172.7 | 2,911.1 | 1,572.5 | 15.8 |
| 10,000 | 128² | 64 | 155.5 | 568.0 | 684.7 | 1,572.5 | 37.0 |
| 10,000 | 128² | 128 | 156.6 | 411.1 | 480.4 | 1,572.5 | 69.1 |
| 10,000 | 128² | 256 | 154.2 | 366.7 | 383.6 | 1,572.5 | 137.6 |
| 10,000 | 512² | 128 | 617.1 | 5,816.3 | 5,061.4 | 1,576.3 | 76.7 |

At 128² the full map was faster in these runs. Pick smaller batches if memory is tight. With 128 sites per batch, moving to 16 times as many cells added 7.6 MiB to streaming peak usage. A separate PyTorch dispatch trace of the 512² example inspected 392,365 CUDA tensor outputs. The largest contained 2,097,152 elements (524,288 directions × four ports). A single batch spanning the entire grid would require 33,554,432 elements. This trace covers operator outputs and cannot see scratch space inside native kernels.

The device-wide memory snapshots after the 512² reference and streaming runs were 2,902.5 and 1,326.5 MiB respectively. Those readings include other processes and reserved memory.

## Reproduce and check every cell

```bash
for sites in 1024 4096 10000; do
    python bench/rt/network.py --device cuda --num-tx "$sites" --batch-size 128 --repeats 5
done
for batch in 16 64 256; do
    python bench/rt/network.py --device cuda --num-tx 10000 --batch-size "$batch" --repeats 5
done
python bench/rt/network.py --device cuda --num-tx 10000 --side 512 --reference-rows 32 --batch-size 128 --repeats 5
```

The 128² reference uses a full map. At 512², pass `--reference-rows 32` to avoid allocating a full 10,000-site stack. The benchmark solves 16 disjoint strips at the original cell centers and concatenates just four metrics. Both references use the same propagation model and an independent dense reduction. The strip option requires a power-of-two grid side on a single device. [Boundary tests](../python/tests/bench/test_network.py) compare even and uneven strips to a small full grid.

All seven configurations passed. At 512², 120,338 cells had coverage. All 262,144 serving rows matched exactly, including `-1` for uncovered cells. Maximum absolute differences were 0 W for best RSS, 1.86 × 10⁻⁹ W for interference and 5.96 × 10⁻⁸ for linear SINR. Each element passed `rtol=2e-5, atol=1e-14`. [CPU checks](../python/tests/rt/test_network_scale.py) exercise 10,000 co-located sites, a weak-interference sum in float64, ties, muting, BVH reuse and an allocation-size limit on a smaller grid.

## Resident coverage

Build from this checkout for `rt.Engine`. Prepare the scene once and supply one row per transmitter in the original scene order. The default computes direct coverage on a fixed planar grid. Enable [sampled Jones paths](#mixed-coverage-profiles) with a positive `max_depth`. Use `RadioMapSolver` for diffraction, per-TX layers or gradients.

```python
import torch
import sionna_rs.rt as rt

scene = rt.load_scene(rt.scenes.simple_street_canyon)
scene.tx_array = rt.PlanarArray(1, 4)
xyz = torch.tensor([[-8., 0., 6.], [8., 0., 6.]])
scene.set_transmitters(xyz, powers_dbm=30.)
frames = torch.stack([xyz, xyz + torch.tensor([1., 0., 0.])])
powers = torch.tensor([[30., 30.], [28., -torch.inf]])

with rt.Engine(scene, size=[64., 32.], center=[0., 0., 1.5], cell_size=[1., 1.],
               devices="auto", gpu_memory_utilization=.85) as engine:
    baseline = engine.solve()
    for coverage in engine.simulate(frames, powers_dbm=powers):
        print(coverage.tx_names, coverage.sinr.mean().item())
```

- Omit `devices` for the scene device. With a CUDA build, `"auto"` takes visible GPUs in order, up to the TX count. It falls back to CPU when CUDA is unavailable. On shared machines set `CUDA_VISIBLE_DEVICES` or select local indices explicitly, e.g. `devices=[1, 2]`. Auto selection does not check other users' workloads.
- Each GPU holds the BVH, grid and TX state. It traces its own TX rows. In one process the first device gathers the per-cell winners, best powers and interference and returns a complete map. To reuse a torchrun process group, omit `devices`, bind the local GPU before creating the scene and pass `distributed=True`. All ranks must call the same operations in the same order with identical scenes and inputs. Each rank receives a complete map. The group remains caller-owned.
- For a live feed, call `solve(positions, powers_dbm=...)` per frame. Positions are metres with shape `[TX, 3]`. Omitted fields revert to the prepared values. Powers may be scalar or `[TX]`, with `-torch.inf` for muted sites. `simulate` takes `[frames, TX, 3]` positions and also accepts `[frames, TX]` powers. The iterator stages the supplied input block on the primary device and yields independent results. Supply bounded blocks for long runs. Keep inputs unchanged during iteration.
- A session freezes geometry, orientation, frequency, arrays and beams. Prepare another session to change them. Use a single caller and a consistent CUDA stream per device. Call `close()` or exit the context to release buffers. Returned maps remain valid.
- Direct coverage uses CUDA Graph capture to amortize setup over repeated solves. Pass `cuda_graph=False` for eager execution. The CPU runs the same tiles eagerly. `engine.estimate` reports the tile plan. Choose `memory_budget="512MiB"` or use `gpu_memory_utilization` to take a fraction of the least free device memory at setup. This is a tile sizing estimate. Allow separate space for geometry, graph pools, input frames and retained results. The fraction has no effect on CPU.

### Distributed input checks

With `distributed=True`, `rt.Engine` checks that the ranks prepared the same
grid, BVH, ordered TX state, arrays, beam inputs and propagation settings.
Sampled maps include material parameters. Each `solve` or `simulate` call
also checks the prepared configuration, operation, positions and powers. A simulation checks the whole input block once, including its length.
Keep it unchanged and consume the iterator in lockstep on every rank.

Each rank computes local digests on the CPU and exchanges one fixed-size
146-byte record per check. This requires a device-to-host read for CUDA inputs.
Use bounded simulation blocks for repeated frames. The check compares exact
representations, including beam formats and tensor dtypes. Use identical
inputs and custom pattern implementations on all ranks. It cannot verify
arbitrary Python callbacks or recover an absent rank. Every rank must enter
the operation with a valid scene and initialized process group on the correct
device. Mismatched inputs raise `ValueError` on every participating rank before
the coverage reductions. Correct the inputs and retry together.

The two-process Gloo test runs in the ordinary CPU suite. To exercise the
NCCL test explicitly on a CUDA build, run

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4 -m pytest -q python/tests/rt/test_coverage.py -k nccl_engine
```

The test deliberately changes geometry, materials, grid, beams, TX state,
frame count and call order on different ranks. It then compares a mixed
three-TX map with the ordinary single-device solver. Four ranks give one
empty shard. On a shared host with four RTX 4090 D GPUs, the moving-TX
benchmark below verified all 32 frames at 10,000 sites with input checks
enabled. With `--distributed --frames 32 --verify-all`, the benchmark
measured 31.33 maps/s over 1.02 s after warm-up on PyTorch 2.15.0+cu132.

### Moving-TX benchmark

[The benchmark](../bench/rt/engine.py) reuses the four-port street setup above at 128 × 128 cells and moves every transmitter 0.03125 m along x per frame. Each batch covers up to 128 sites and the entire grid. It retains all maps across graph replays and session shutdown, then compares them with independent calls to the ordinary single-device streaming solver using 4,096-cell tiles.

```bash
python bench/rt/engine.py --num-tx 8 --frames 3 --verify-all
for cards in 1 1,2 0,1,2,3; do
    CUDA_VISIBLE_DEVICES=$cards python bench/rt/engine.py --cuda --frames 64
done
CUDA_VISIBLE_DEVICES=0,1,2,3 python bench/rt/engine.py --cuda --frames 64 --verify-all
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4 bench/rt/engine.py --cuda --distributed --frames 256 --verify-all
```

On one host with four RTX 4090 D GPUs, driver 580.126.09 and PyTorch 2.15.0+cu132, the following single-process runs used 10,000 sites and 64 frames each. These are individual warm throughput runs. The timed section includes input validation, device copies, recomputation, merging and output retention. It excludes scene loading, staging frames on the primary GPU, engine setup, warm-up, reference checks and plotting.

| GPUs | Setup with capture (s) | Maps/s | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 4.02 | 7.88 | 1.00× |
| 2 | 4.90 | 15.68 | 1.99× |
| 4 | 5.70 | 31.21 | 3.96× |

The table runs checked the first, middle and last frames. A separate four-GPU run checked all 64 frames at 31.02 maps/s. Before distributed input checks were added, two runs with four processes and NCCL 2.30.7 checked all 256 frames at 31.07 and 30.87 maps/s, splitting the independent reference solves across ranks. All serving indices agreed exactly. RSS, interference and SINR passed `rtol=2e-5, atol=1e-14`. These runs use a fixed grid and preloaded inputs. See the separate [independent request measurements](#independent-coverage-requests) for queueing and dispatch.

## Independent coverage requests

Use `rt.EnginePool` when multiple callers need coverage maps. The simplest setup shares one planar grid. For example, keep the scene and tensors from [resident coverage](#resident-coverage) and submit two different deployments.

```python
from concurrent.futures import as_completed

with rt.EnginePool(scene, devices="auto", max_pending=32, max_batch_size=4,
                   size=[64., 32.], center=[0., 0., 1.5], cell_size=[1., 1.]) as pool:
    jobs = {pool.submit(pos, powers_dbm=power): i
            for i, (pos, power) in enumerate(zip(frames, powers, strict=True))}
    for job in as_completed(jobs):
        result = job.result()
        print(jobs[job], result.rss.device, result.sinr.mean().item())
    print(pool.groups, pool.completed, pool.batches)
```

For a single producer, `pool.simulate(frames, powers_dbm=powers)` yields maps in input order. It keeps at most `max_pending` outstanding results. Keep the input block unchanged while iterating. For live traffic, `submit` copies a frame to CPU and returns a standard Python future. Workers move that snapshot to the selected group. Positions and powers are optional and default to the prepared deployment.

- **Group size.** Omit `devices` to stay on the scene device. `"auto"` selects all visible GPUs with a CUDA build and falls back to one CPU worker. Restrict visibility on shared machines. By default each GPU handles independent requests. With `devices=[0, 1, 2, 3]` and `devices_per_worker=2`, two groups split each assigned frame across two GPUs. The group size must divide the device count. A pool runs in one process.
- **Dispatch.** Free groups take the oldest waiting requests. `max_batch_size` defaults to 1. Larger settings prepare an additional fixed-size graph per GPU. A singleton starts immediately on its own graph. When several jobs are waiting, the worker traces them together and reduces interference separately for each frame. Partial batches repeat the last frame to fill unused slots and discard the extra outputs. A supplied tile budget is divided among the single-frame and batched buffers. Each group has its own copy of the scene.
- **Admission and delivery.** `max_pending` limits waiting jobs. A full queue raises `queue.Full`. A waiting future can be cancelled. Execution errors propagate through `result()`. Returned tensors live on the group's first device and are ready for use when the future completes. Use `.cpu()` or `.to(device)` before stacking tensors from different groups. Retrieve results outside worker callbacks. Closing stops admission and waits for accepted work. Retaining results consumes additional memory.
- **Counters.** `completed` counts successful frames and `batches` counts successful dispatches per group. Compare them to see how often waiting frames shared a launch.

### Mixed coverage profiles

A request can select a prepared grid, deployment or propagation model by name.
The following example reuses the street scene and `xyz` from [resident coverage](#resident-coverage).

```python
for material in scene.radio_materials.values():
    material.scattering_coefficient = .35

profiles = {
    "coarse": dict(cell_size=[4., 4.]),
    "street": dict(max_depth=2, samples_per_tx=1024, transmission=True,
                   diffuse_reflection=True, seed=42),
}
with rt.EnginePool(scene, devices="auto", profiles=profiles, adaptive=True,
                   max_batch_size=4, size=[64., 32.], center=[0., 0., 1.5],
                   cell_size=[1., 1.]) as pool:
    jobs = [pool.submit(xyz, profile=name) for name in ("default", "street", "coarse")]
    maps = [job.result() for job in jobs]
    print(pool.stats["street"])
```

- Profiles inherit the default options. Pass `scene=other_scene` in a profile for another TX count or layout. Use that scene's TX order in `submit` and `simulate`. Each device holds one geometry snapshot per distinct scene object. Profiles share the snapshot and frozen materials. Grids, beams and replay buffers are prepared up front. Reopen the pool to change the snapshots. Allow memory for every profile.
- The same propagation options work on `rt.Engine`. A positive `max_depth` enables Jones specular reflection with 1,024 rays per TX by default. Set `transmission=True` for thin slabs, `diffuse_reflection=True` for scattering, `specular_reflection=False` to omit specular paths or `los=False` to omit direct paths. The seed controls diffuse directions. Direct and sampled powers from a given TX contribute to the same serving candidate. For a reference use `Network.coverage` with `reflection_model="jones"` and `refraction` equal to `transmission`.
- By default sampled profiles trace one frame per group at a time, with concurrent launches across its GPUs. The surviving ray count varies, so these profiles run eagerly. Budget estimates cover direct tiles. Reserve extra memory for rays and a full grid of gains per active TX in the batch. Reduce `tx_batch_size` (default 16 for sampled profiles) or `samples_per_tx` to reduce this cost.
- Each dispatch starts with the oldest live request. Only requests on its profile can join it. With `adaptive=True`, the pool tries unseen idle groups, then favors the group with the lowest smoothed single-frame time and periodically probes other groups. Group membership stays fixed. A partial batch runs as singles. A full batch that costs over 5% more per frame than singles triggers eight single dispatches before the next batch probe. After 16 successive full batches the worker samples a single again.
- `pool.stats[name]` gives a snapshot in device group order. Each entry includes the effective capacity, completed frames, dispatch count and smoothed per-frame times in ms for singles and full batches. Times include staging and device synchronization and exclude queueing. An unmeasured mode has value `None`. The newest measurement receives a weight of 0.25 after the first sample.

#### Shared four-GPU check

The [benchmark](../bench/rt/engine_pool.py) interleaves five direct 64 × 64 maps,
two direct 32 × 32 maps and one 64 × 64 Jones map per eight submissions. The
Jones map includes reflection, transmission and diffuse scattering at depth two
with 256 rays per TX. Each run used 32 moving four-port TXs, one worker per
RTX 4090 D, PyTorch 2.15.0+cu132 and 16 outstanding requests on a shared host.

```bash
run_profile_benchmark() {
    CUDA_VISIBLE_DEVICES=0,1,2,3 python bench/rt/engine_pool.py --profiles --cuda --shared \
        --num-tx 32 --frames "$1" --concurrency 16 --batch-size 4 --verify-all --output "$2-$1.json" ${3:+"$3"}
}
run_profile_benchmark 64 fixed
run_profile_benchmark 64 adaptive --adaptive
run_profile_benchmark 512 adaptive --adaptive
run_profile_benchmark 512 fixed
```

| Frames | Dispatch | Maps/s | P50 (ms) | P95 (ms) |
| ---: | :--- | ---: | ---: | ---: |
| 64 | Fixed | 217.4 | 11.3 | 155.0 |
| 64 | Adaptive | 232.5 | 12.5 | 138.8 |
| 512 | Adaptive | 217.6 | 28.2 | 163.5 |
| 512 | Fixed | 222.2 | 28.1 | 238.2 |

These are single warm runs in table order, with setup and verification outside
the timer. All 1,152 serving maps matched ordinary single-device coverage
exactly in serving indices. RSS, interference and SINR passed `rtol=2e-5,
atol=1e-14`. Adaptive dispatch had lower P95 in both runs. Throughput changed
direction between runs. Measure the actual workload before enabling it.
Separate regression tests compared a seven-TX Jones solve sharded across
one, two and four GPUs against the single-device solver.

### Continuous sampled coverage

Use `continuous=True` when several callers request sampled Jones maps on
the same deployment. The pool can start new frames while earlier frames
are still tracing. For example, reuse the street scene and `xyz` above.

```python
with rt.EnginePool(scene, devices="auto", max_batch_size=4, max_pending=16,
                   continuous=True, gpu_memory_utilization=.8, tx_batch_size=1,
                   size=[64., 32.], center=[0., 0., 1.5], cell_size=[1., 1.],
                   max_depth=2, samples_per_tx=256, transmission=True,
                   diffuse_reflection=True) as pool:
    jobs = [pool.submit(xyz + torch.tensor([i / 32., 0., 0.])) for i in range(16)]
    maps = [job.result() for job in jobs]
    print(pool.stats["default"])
```

Each group advances one TX batch per active frame at each step. It can
admit waiting frames from the same profile up to `max_batch_size`. An older
request for another profile stops refills until the current frames finish.
TX rows sharing an array can use one launch even when their frame offsets
differ. Each frame retains its own serving and interference accumulators.
The last TX batch on the busiest device determines when a frame completes.
Use `devices_per_worker=2` to shard each frame across a pair of GPUs.

Direct profiles retain their fixed graphs. For sampled profiles, the live
memory limit determines how many frames can join each step. With
`adaptive=True`, idle group selection uses measured step time per active
frame. Continuous batching can also be enabled on individual profiles.

- `memory_budget` limits the estimated number of slots. Each estimate
  includes direct tiles, a gain grid for the active TXs, transient Jones
  fields and pending paths. Inspect `slot_bytes` in the group statistics.
- Before each GPU step, the group checks the least free memory on its
  devices. It uses a fraction of that memory (default 0.8, adjustable with
  `gpu_memory_utilization`) and attempts at least one frame. Choose either
  the explicit budget or the fraction. Geometry, retained maps, allocator
  reserves and other workloads can change actual usage.
- If memory drops, the worker can split the next step across smaller
  groups of frames. A CUDA allocation failure while computing combined
  gains also triggers a split. The worker retries before adding those
  gains to any frame and lowers the limit for eight steps. A failure on
  one frame or during staging or reduction propagates to the active jobs.
  Reduce `tx_batch_size` or `samples_per_tx` if a single frame cannot fit.
- `steps` counts scheduling iterations and `frame_steps` counts all the
  frames advanced in those iterations. Their ratio gives average active
  frames per step. `batches` counts iterations delivering completed maps.
  `peak_active`, `step_ms`, `last_limit`, `limited_steps` and `oom_retries`
  report occupancy, smoothed milliseconds per active frame per step,
  the latest limit, steps below capacity and failed gain launches retried.

#### Varying the load

The [benchmark](../bench/rt/continuous_coverage.py) repeats eight poses and
compares every output with single-device coverage outside the timed region.
Each window retains only its own outputs. The JSON includes per-group work,
P50 and P95 request latency, per-device peak PyTorch allocation and memory
after releasing the results. On Linux it also records process RSS.

```bash
python bench/rt/continuous_coverage.py --windows 270 --frames 16 --concurrency 1 4 12 \
    --num-tx 6 --tx-batch-size 3 --samples 128 --output cpu.json
CUDA_VISIBLE_DEVICES=0,1,2,3 python bench/rt/continuous_coverage.py --cuda --shared --baseline --output baseline.json
CUDA_VISIBLE_DEVICES=0,1,2,3 python bench/rt/continuous_coverage.py --cuda --shared --output rolling.json
```

On a shared host with four RTX 4090 D GPUs and PyTorch 2.15.0+cu132, the
default GPU commands used four independent workers. Each map had 16 TXs,
two batches of eight TXs, 256 rays per TX, depth two and 64 × 64 cells.
Each mode ran four windows of 32 maps, alternating 2 and 16 outstanding
requests. The table shows both windows for each load in run order.

| Outstanding | Scheduling | Maps/s | P95 (ms) | Highest per-GPU peak (MiB) |
| ---: | :--- | ---: | ---: | ---: |
| 2 | One frame | 29.9 / 26.9 | 70.8 / 88.8 | 12.8 |
| 2 | Continuous | 25.3 / 35.1 | 132.0 / 77.5 | 16.0 |
| 16 | One frame | 17.2 / 16.8 | 964.3 / 973.7 | 12.8 |
| 16 | Continuous | 47.7 / 49.6 | 390.2 / 391.7 | 23.1 |

All 256 maps matched in serving index. RSS, interference and SINR passed
`rtol=2e-5, atol=1e-14`. GPU allocation returned to the warm level after
each window. These short runs showed a throughput benefit at 16 outstanding
requests and inconsistent results at two. Peak allocation excludes memory
reserved by the allocator and CUDA driver.

A separate shared four-GPU run used two groups of two devices, with four
TXs per batch on each GPU. To repeat it, add `--devices-per-worker 2
--tx-batch-size 4 --windows 2 --concurrency 16` to each GPU command above.
Continuous batching ran first. All 128 maps matched the reference.

| Scheduling | Maps/s | P95 (ms) | Highest per-GPU peak (MiB) |
| :--- | ---: | ---: | ---: |
| One frame | 8.84 / 8.86 | 1833.0 / 1853.7 | 11.9 |
| Continuous | 29.88 / 31.75 | 595.6 / 609.9 | 16.9 |

The CPU command verified 4,320 maps across 270 windows over 84.2 timed
seconds. Process RSS was 411.9 MiB after the first window and 410.7 MiB
after the last. The GPU runs used short shared sessions. Sustained GPU
stability over hours remains untested. The regression suite injects
allocation failures to check that splitting never double-counts powers.

### Choose a schedule by measurement

Use `EnginePool.tune` for a single recurring workload when the best device layout is unknown. Sampled workloads probe only batch size one unless you pass `continuous=True`. Prepare multiple profiles with the ordinary constructor. Set `concurrency` to the number of independent requests you expect to have outstanding. For example, with the street scene above, run

```python
with rt.EnginePool.tune(scene, devices="auto", concurrency=8, max_batch_size=4,
                        size=[64., 32.], center=[0., 0., 1.5], cell_size=[1., 1.]) as pool:
    print(pool.groups, pool.max_batch_size)
    for trial in pool.tuning:
        print(trial.devices_per_worker, trial.max_batch_size, trial.maps_s, trial.p95_ms, trial.skipped)
    results = list(pool.simulate(frames, powers_dbm=powers))
```

- Calibration uses the prepared scene's initial TX positions and powers. It tries all equal group sizes that divide the visible device count and fit the number of transmitters. For each layout it tries powers of two from 1 through the smaller of `max_batch_size` and `concurrency`, including that upper bound. Set `max_pending` at least as high as `concurrency`.
- Each candidate runs alone. After warm-up, every repeat submits twice the larger of device count and target concurrency, replacing completed requests as they finish. The highest median throughput wins, with lower P95 latency breaking ties. The default is three repeats. Very short probes can be noisy. Check `pool.tuning` and increase `repeats` if needed.
- The tuner takes a single budget snapshot before the trials. A supplied `memory_budget` or `gpu_memory_utilization` applies across candidates. Otherwise CUDA uses the least free device memory for the tile estimate. A candidate exceeding its tile budget or reporting CUDA out of memory records a skip reason. Other solver errors propagate. A worker reuses pinned host buffers to stage inputs directly into its GPU buffers.
- The winner starts with clean counters. Group membership stays fixed for the session. Tuned workers launch a multi-frame graph only for a full batch. With fewer requests they dispatch immediately on the single-frame path. Calibration can be expensive for large scenes. Use the ordinary constructor for a known fixed layout or to avoid startup trials. Retune when the grid, station count or traffic level changes substantially.

To record calibration separately from a new stream of requests, run the [pool benchmark](../bench/rt/engine_pool.py) with `--tune`. The JSON includes the trial table, setup time and independent verification results.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python bench/rt/engine_pool.py --cuda --shared --tune --concurrency 16 --frames 512 --verify-all --output pool.json
```

The following short runs used a shared host with four RTX 4090 D GPUs, PyTorch 2.15.0+cu132 and 64 four-port transmitters on a 64 × 64 street grid. Each row used a new process. Setup includes calibration, rebuilding the selected pool and warming it up. Each timed run used 512 new moving-TX frames. All 1,024 maps matched ordinary single-device coverage under the tolerances below.

| Outstanding requests | Candidates | GPUs per group | Batch capacity | Setup (s) | Maps/s | P95 ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 1 | 1 | 5.64 | 2,180 | 0.53 |
| 16 | 9 | 2 | 4 | 6.63 | 3,531 | 5.36 |

These are separate workload observations. The timed intervals lasted under a quarter second each. Use longer trials on the target hardware before deciding how to deploy a pool.

### Shared GPU measurements

The [queue benchmark](../bench/rt/engine_pool.py) used four shared RTX 4090 D GPUs, PyTorch 2.15.0+cu132, 64 moving four-port transmitters and a 64 × 64 street grid. With up to 64 outstanding requests, each configuration processed 2,048 frames. Latency runs from the start of submission to completion and includes queueing and transfers. Timing excludes preparation, warm-up and reference checks.

| GPUs per group | Max frames per batch | Maps/s | P50 ms | P95 ms |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 552 | 120.03 | 153.37 |
| 1 | 1 | 1,569 | 5.25 | 20.89 |
| 1 | 4 | 1,743 | 4.58 | 11.32 |

Other jobs shared the devices throughout these short sequential measurements. The long run checked the first, middle and last frame of each configuration. A second 128-frame workload with up to 16 outstanding jobs checked every frame of all three configurations against ordinary one-GPU coverage. It measured 1,786 maps/s with one GPU per group and single-frame dispatch, and 1,617 maps/s with up to four frames per batch. Start with single-frame dispatch and measure batching at the expected request rate.

```bash
python bench/rt/engine_pool.py --num-tx 7 --side 16 --frames 12 --verify-all
CUDA_VISIBLE_DEVICES=0,1,2,3 python bench/rt/engine_pool.py --cuda --shared --verify-all --frames 128
CUDA_VISIBLE_DEVICES=0,1,2,3 python bench/rt/engine_pool.py --cuda --shared --frames 2048 --concurrency 64
```

## Multi-GPU validation protocol

Use one process per GPU on one host. Bind the device by local rank before scene creation. Check that all ranks agree on ordered TX names, positions, powers, arrays, beams, geometry, grid and thermal noise. Each device must fit the replicated scene. Set a finite process-group timeout and retain the failing rank's logs if a collective stalls.

The existing [partition](../python/sionna_rs/rt/radio_map_solvers/transmitter_batches.py) assigns global row `i` to rank `i % world_size`. The [reduction](../python/sionna_rs/rt/radio_map_solvers/coverage.py) finds maximum RSS, selects the lowest winning global row, then sums interference excluding that winner. For float32 the three collective inputs total 16 bytes per cell per rank. Actual link traffic depends on the collective algorithm and interconnect.

Compare one, two and four GPUs at fixed total work, starting at 1,024 sites. Include uneven shards, more ranks than sites, tied winners on different ranks, interleaved array types, all sites muted and a weak interferer beside a strong server. Check that empty ranks enter every collective. Report per-rank work and collective time to expose imbalance. Combine the 10,000-site and NCCL cases only after each passes independently.

## Acceptance and reporting

- Require exact serving indices on every rank, including the lowest row on ties and `-1` without coverage. Compare RSS and interference in watts and linear SINR against the reference with `rtol=2e-5` and `atol=1e-14`. For the weak-interferer case also require a positive result and check against an explicit float64 sum of non-serving powers with zero absolute tolerance.
- Require completion within the recorded device budget, no full site-by-cell allocation during streaming and no collective timeout. Record out-of-memory failures and skipped configurations explicitly.
- Record commit, wheel, GPU model and count, interconnect, driver, PyTorch, CUDA and NCCL versions, seed, grid, batch sizes and dtype. After warm-up, synchronize and time at least five solves including the reductions. Report the median of the slowest rank per repeat and the largest incremental PyTorch peak across devices. Record total device memory use separately to capture the replicated scene and NCCL allocations.
- Compute speedup from single-GPU streaming time divided by distributed streaming time at the same workload and batch settings. Report correctness and speedup separately, including slowdowns.

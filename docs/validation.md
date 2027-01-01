# Validating experiments

Sionna 2.2.1 and Sionna RT 2.2.1 are the reference versions. Each result depends on the model options, dtype and device. A file with a corresponding implementation can still lack specific propagation effects or gradients.

## Monte Carlo sweeps

Sionna's [sim_ber](https://github.com/NVlabs/sionna/blob/v2.2.1/src/sionna/phy/utils/misc.py) returns BER and BLER. Here you can also request counts and a stopping reason at each point. The two-value return remains the default.

```python
import torch
from sionna_rs.links import CodedQAMLink
from sionna_rs.phy.utils import sim_ber

torch.manual_seed(42)
link = CodedQAMLink(k=64, n=64, num_bits_per_symbol=2, fec=None)
ber, bler, stats = sim_ber(
    link, [0., 4., 8., 12.], batch_size=128, max_mc_iter=20,
    early_stop=False, verbose=False, return_stats=True,
)
low, high = stats.bler_interval(0.95)
print(stats.block_errors, stats.nb_blocks, stats.status)
print(bler, low, high)
```

- Rates retain zeros for unreached points. Filter with `stats.nb_blocks > 0` before plotting. A measured zero has a positive sample count and a nonzero upper confidence limit. An unmeasured point has NaN interval endpoints.
- Clopper–Pearson limits apply pointwise to independent, identically distributed block outcomes with a predetermined sample count. Shared fading, repeated batches or data-dependent batch sizes can violate these assumptions. The interval method rejects sweeps with error-count targets, callbacks or interruptions. It makes no coverage claim for the entire curve or for individual coded bits.
- QAM and OFDM links draw a fresh seed for each call by default. Seed the sweep once with `torch.manual_seed`. To reproduce the old fixed input explicitly, pass `seed=0, offset=0` to a single link call. The OFDM TDL channel uses its own generator or the device default.
- The fused OFDM link requires SISO. For multi-antenna links, use the separate MIMO and OFDM blocks. PUSCH CUDA Graph calls now return independent tensors. Remeasure latency if comparing to versions that returned the same buffers on successive calls.

## Resume a Monte Carlo sweep

For long runs, give each experiment a private file and an ID that identifies the full model configuration. Run this example once in a fresh directory. Run it again with `resume=True` to continue from the last saved batch. A finished file returns its recorded totals without running more batches.

```python
import torch
from sionna_rs.links import CodedQAMLink
from sionna_rs.phy.utils import SimCheckpoint, sim_ber

torch.manual_seed(77)
link = CodedQAMLink(96, 96, num_bits_per_symbol=4, fec=None, channel="rayleigh")
checkpoint = SimCheckpoint("rayleigh.npz", run_id="16qam-rayleigh-96-v1",
                           every=2, resume=False)
ber, bler, stats = sim_ber(
    link, [0., 4., 8.], batch_size=32, max_mc_iter=5,
    early_stop=False, verbose=False, return_stats=True, checkpoint=checkpoint,
)
print(stats.bit_errors, stats.nb_bits)
```

The first save precedes the first batch. A save occurs every `every` batches within a point (default 100), at each point boundary and on normal completion. Each update replaces the previous NPZ file atomically. An interrupt may require replaying unsaved work. Resume uses the stored counters and random states from the same boundary. If the interruption happens inside a batch, that batch is retried. The partial results from `forward_keyboard_interrupt=False` may include work newer than the file.

- Use one writer per path on a local filesystem that supports hard links and atomic replacement. A fresh job refuses to overwrite an existing file. Load only trusted experiment files.
- Resume restores process-wide PyTorch CPU and initialized CUDA generators. Initialize CUDA before starting a GPU experiment and keep the same visible devices. Pass private generators in the same order on both runs, for example `generators=(tdl_rng,)` if you constructed a TDL with `generator=tdl_rng`.
- The file checks the sweep parameters, PyTorch version, generator devices, run ID and standard `CodedQAMLink` settings when the link is passed directly. Use a different ID after changing custom code, weights or channel parameters. Recreate the model outside the checkpoint. The file omits model state, Python and NumPy RNGs, and callback state. Stateful models and callbacks are unsupported.
- Repeatability assumes deterministic operations on the same hardware and software. Avoid other consumers of the saved random streams. The checkpoint retains the original stopping rules and confidence interval restrictions.

## Ray tracing

**Diffuse path power is experimental.** In `PathSolver`, the optional
`diffuse_reflection=True` search keeps a limited set of first-hit candidates
while scaling contributions by the total ray count. For a single reflector
with diffuse scattering, the sum of individual path powers decreased as the
launch count grew from 4,096 to 65,536. The discrepancy from Sionna RT 2.2.1
appeared even below the public path cap. Avoid this branch for absolute
power, calibrated channels or convergence studies. The default disables
diffuse paths. Planar `RadioMapSolver` uses separate diffuse transport.

| Operation | Validated behavior and limits |
|---|---|
| PathSolver and RCSSolver | Synthetic arrays only. Antennas are ordered by polarization then physical element. Per-element tracing raises `NotImplementedError`. |
| PathSolver | [UTD diffraction](diffraction.md) supports single-edge paths, optional open edges and one specular bounce before or after the edge. The solver traces at most 4096 paths per receiver/transmitter pair. Moving surface interactions contribute to Doppler. |
| CIR, CFR and taps | Solver-generated paths reference delay and phase to each link's first arrival by default. Use `normalize_delays=False` for absolute propagation phase. Power normalization averages across antenna pairs within a link. |
| RadioMapSolver | Mesh maps support LoS only. The planar [Jones model](transmission.md) supports combinations of specular reflection, thin-slab transmission and diffuse scattering. Planar [diffraction](diffraction.md#map-the-contribution-of-reflected-diffraction) sums path powers at cell centers and optionally includes a single specular reflection before or after an edge. The scalar specular beam model assumes single polarization and 45° incidence. Use `refraction=False` for reflected beams without transmission. Ray hits and cell assignments are discrete. Coverage summaries are inference-only. Default weights are normalized across ports. Use `precoding_vec="element"` for element-only maps. |
| [Network](network-api.md) | Single-carrier inference. Power changes reuse a fixed planar snapshot. New positions, angles and beams retrace the affected sectors. [Repeated edits](network-api.md#repeat-a-deployment-with-different-powers) reuse gains within the same sweep when the sector layer fits its cache. Automatic tile sizing and streaming user tracks cover direct paths only. [Sparse paths](sparse-paths.md) allow different TX arrays and a common RX array. |
| [Mobile networks](mobile-network.md) | Scene queries evaluate LoS. Full planar maps supply cell-level samples with any solved reflections. SYS uses discrete handovers, fixed co-channel interference from all other transmitting sites, equal airtime and demand-capped Shannon rates. |
| Sampling | PathSolver and the RadioMapSolver launch lattice are deterministic. On diffuse maps `seed` changes the outgoing scattering directions. Trials with the same seed share random numbers across transmitters on a device. CPU and CUDA use different random streams. [Adaptive sampling](network-api.md#refine-sampling-independently-for-each-transmitter) monitors whole-grid gain changes per TX. |

## System simulation

`simulate_slots` runs its multi-slot loop on the CPU. CUDA inputs are copied to the host and results return to the device of `pathloss`. Include both transfers when measuring end-to-end latency. Supply matching, nonempty `[batch, slots, users]` tensors for path loss and interference plus noise.

## Wheel checks

Use separate environments for CPU and CUDA. Both builds have the same distribution name and version. The release helper stages the Python sources and checks the wheel contents. It leaves a local editable installation untouched.

For CPU follow the [build instructions](../README.md). For CUDA use a Linux environment with a compatible CUDA-enabled PyTorch, driver, Rust, maturin and CUDA toolkit with tileiras (development setup uses 13.3). The build compiles a fresh kernel cache using the staged extension, then verifies the extension in the final wheel is identical. For an RTX 3080, run

```bash
python tools/build_wheel.py --cuda --arch sm_86
```

Use `--arch sm_86 --arch sm_89` to reproduce the 0.2.0 GPU targets. Omit all `--arch` arguments to target every architecture listed in `tools/kernel_cache.py` and write to `dist/cuda`. A single-architecture wheel is for local use on matching hardware. In a fresh test environment with PyTorch installed, run

```bash
python -m pip install dist/sm_86/*.whl
python -m sionna_rs.doctor --device cuda
```

A nonzero diagnostic exit means the requested native path failed. The JSON identifies the loaded extension and package versions. This checks one forward and backward operation. Run `pytest python/tests` with the test dependencies for broader coverage. Tests needing unavailable GPU hardware or optional reference libraries skip.

On a CUDA build host, force the bundled compiler stand-in to expose missing cache entries even when a full toolkit is installed. Run from the checkout with the installed wheel and the test dependencies.

```bash
export CUTILE_TILEIRAS_PATH="$(python -c 'from sionna_rs._kernel_cache import KERNELS; print(KERNELS / "tileiras")')"
python -m sionna_rs.doctor --device cuda
pytest -q python/tests
```

Check the GPU cases actually ran. The suite exercises RT ray and bounce counts, SYS dimensions and signed ILLA fill values, convolutional and OSD codes and MIMO detection. A fixed random stream checks HARQ outcomes against the transport block error probability, including a high-SINR case where a code block can still fail. Repeat on each target architecture before claiming support.

### RT regression checks for a development build

The [Lambertian field tests](../python/tests/_ops/rt/test_lambertian.py)
cover one and two incident polarizations, grazing angles, the pole basis,
zero fields and CUDA Graph replay. The [city mesh comparison](network-scaling.md#compare-native-and-tensor-scattering)
checks the final coverage with native scattering enabled only on the
streaming side. The [mirror search benchmark](diffraction.md#search-a-city-mesh)
checks each visible path in order. The [edit cache tests](../python/tests/rt/test_edit_cache.py)
check both results and tracing work after repeated or partial edits,
in-place input changes, eviction and interrupted solves.

### 0.2.0 installed-wheel checks

The Linux CUDA wheel includes 131 precompiled kernels per architecture,
built with CUDA 13.3. Both GPU checks used PyTorch 2.15.0+cu132 and the
bundled compiler stand-in. The targeted suites cover EESM stability, RT
native operations, resident coverage, mixed maps and continuous batching.
The RTX 3080 run also included the coverage accumulator tests. Multi-device
cases skip when only one GPU is visible.

| Environment | Passed | Skipped | Failed |
|---|---:|---:|---:|
| CPU, PyTorch 2.15.0+cpu, full suite with reference libraries | 1,266 | 399 | 0 |
| RTX 3080, sm_86, targeted | 118 | 7 | 0 |
| RTX 4090 D, sm_89, shared host, targeted | 108 | 6 | 0 |

The public EESM API now stabilizes the exponential mean before applying
the configured clamp. At a constant linear SINR of 200 with MCS 0, the
result remains 200 with finite gradients. Sionna 2.2.1 in float32 can
underflow in this case. See the [analytic regression tests](../python/tests/sys/test_eesm_stability.py).

### 0.2.0rc1 installed-wheel results

Local Linux x86-64 checks used CPython 3.12.16 and PyTorch 2.15.0+cu132. Both CPU runs hid CUDA devices. The GPU run used an RTX 3080 with the bundled stand-in and 129 kernels built with CUDA 13.3. Each row is a separate run of `pytest -q python/tests`. Device availability and optional reference packages affect collection.

| Wheel and environment | Passed | Skipped | Failed |
|---|---:|---:|---:|
| CPU with reference packages | 1,035 | 300 | 0 |
| CPU without Sionna, Mitsuba, Dr.Jit or Rerun | 778 | 304 | 0 |
| CUDA `sm_86` with reference packages, CPU and GPU tests | 1,513 | 0 | 0 |

The [network benchmark](multi-tx.md#choosing-a-batch-size) checked 1,024 transmitters against full maps on two CPU processes with Gloo (64 × 64 grid) and on one RTX 3080 (128 × 128 grid). Serving indices matched exactly. RSS, interference and SINR matched within `rtol=2e-5, atol=1e-14`. At 128 sites per batch on the GPU, incremental peak PyTorch allocation was 352.4 MiB for full maps and 75.0 MiB for streaming coverage. For separate RTX 4090 D and NCCL checks, see [resident coverage](network-scaling.md#resident-coverage).

## Timing a PUSCH slot

Install Sionna 2.2.1 in the benchmark environment and run

```bash
python bench/links/pusch.py --quick --json pusch-smoke.json
```

Omit `--quick` for all six configurations. The script checks transport block size, coded length, noise variance, output shape, dtype and stability across calls. It rotates the execution order and measures synchronized steady-state latency after warmup. The reference is Sionna eager. Startup and graph capture are excluded. Report the raw measurements, workload and environment with any speedup. Check BLER separately with `python/tests/links/test_pusch.py`.

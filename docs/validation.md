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

## Ray tracing

| Operation | Validated behavior and limits |
|---|---|
| PathSolver and RCSSolver | Synthetic arrays only. Antennas are ordered by polarization then physical element. Per-element tracing raises `NotImplementedError`. |
| PathSolver | Edge diffraction is unavailable. The solver traces at most 4096 paths per receiver/transmitter pair. Moving surface interactions contribute to Doppler. |
| CIR, CFR and taps | Solver-generated paths reference delay and phase to each link's first arrival by default. Use `normalize_delays=False` for absolute propagation phase. Power normalization averages across antenna pairs within a link. |
| RadioMapSolver | Mesh maps support LoS only. Set `max_depth=0`. Planar maps also support specular reflection. Refracted and diffuse power are unavailable. [Per-site precoding](multi-tx.md) is available on LoS maps. Multiple transmit elements without weights use the element pattern alone and issue a warning. |
| Sampling | PathSolver and RadioMapSolver use deterministic sampling. Varying their reserved `seed` argument does not create independent trials. |

## System simulation

`simulate_slots` runs its multi-slot loop on the CPU. CUDA inputs are copied to the host and results return to the device of `pathloss`. Include both transfers when measuring end-to-end latency. Supply matching, nonempty `[batch, slots, users]` tensors for path loss and interference plus noise.

## Wheel checks

Use separate environments for CPU and CUDA. Both builds have the same distribution name and version. The release helper stages the Python sources and checks the wheel contents. It leaves a local editable installation untouched.

For CPU follow the [build instructions](../README.md). For CUDA use a Linux environment with a compatible CUDA-enabled PyTorch, driver, Rust, maturin and CUDA toolkit with tileiras (development setup uses 13.3). The build compiles a fresh kernel cache using the staged extension, then verifies the extension in the final wheel is identical. For an RTX 3080, run

```bash
python tools/build_wheel.py --cuda --arch sm_86
```

Omit `--arch sm_86` to target every architecture listed in `tools/kernel_cache.py` and write to `dist/cuda`. A single-architecture wheel is for local use on matching hardware. In a fresh test environment with PyTorch installed, run

```bash
python -m pip install dist/sm_86/*.whl
python -m sionna_rs.doctor --device cuda
```

A nonzero diagnostic exit means the requested native path failed. The JSON identifies the loaded extension and package versions. This checks one forward and backward operation. Run `pytest python/tests` with the test dependencies for broader coverage. Tests needing unavailable GPU hardware or optional reference libraries skip.

On a CUDA build host you can force the bundled compiler stand-in for the RT tests. This makes missing cache entries visible even when a full toolkit is installed.

```bash
CUTILE_TILEIRAS_PATH="$(python -c 'from sionna_rs._kernel_cache import KERNELS; print(KERNELS / "tileiras")')" \
  pytest -q python/tests/_ops/rt python/tests/rt/test_path_solver.py::test_moving_reflector_doppler_and_velocity_gradient
```

Check that the CUDA cases actually ran. The comparison covers two transmitters, three ray counts (1025, 2048 and 1032) and one to three bounces. Repeat on each target architecture before claiming support.

## Timing a PUSCH slot

Install Sionna 2.2.1 in the benchmark environment and run

```bash
python bench/links/pusch.py --quick --json pusch-smoke.json
```

Omit `--quick` for all six configurations. The script checks transport block size, coded length, noise variance, output shape, dtype and stability across calls. It rotates the execution order and measures synchronized steady-state latency after warmup. The reference is Sionna eager. Startup and graph capture are excluded. Report the raw measurements, workload and environment with any speedup. Check BLER separately with `python/tests/links/test_pusch.py`.

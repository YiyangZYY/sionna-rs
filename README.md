# sionna-rs

A fast rewrite of [Sionna](https://github.com/NVlabs/sionna), NVIDIA's library for simulating wireless communication systems: a Python library whose engine is written in Rust and CUDA, the way NumPy's core is written in C. The goals are to be **faster** and **easier to read and change** than the original, while keeping its scope and its differentiability.

> PHY, SYS and RT have CPU and CUDA implementations. Tests use Sionna 2.2.1 as a reference. Coverage varies by operation and configuration. See [validation and limitations](docs/validation.md) before comparing experiments.

## Testing 0.2.0rc1

See the [release notes](CHANGELOG.md) and [roadmap](docs/roadmap.md). The candidate requires **PyTorch 2.15.0** and Python 3.12+ on Linux x86-64. Pick **one** wheel for each environment. The CPU and experimental CUDA builds share a Python distribution name and version.

- CPU uses the `manylinux_2_34_x86_64` wheel.
- CUDA uses the `manylinux_2_39_x86_64` wheel built specifically for `sm_86` (RTX 3080). Install the matching driver and CUDA build first. The tested command is `python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132`. Use the source build for other targets.

Install the selected file with `python -m pip install /path/to/file.whl`. Run `python -m sionna_rs.doctor` for CPU or `python -m sionna_rs.doctor --device cuda` to require a native GPU operation. Use a fresh environment when switching builds.

## Build and check a CPU wheel

From the repository root with Python 3.12+ and stable Rust, run

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install "maturin>=1.16,<2"
python tools/build_wheel.py --out dist/0.2.0rc1/cpu
python -m pip install dist/0.2.0rc1/cpu/sionna_rs-0.2.0rc1-*.whl
python -m sionna_rs.doctor
```

The diagnostic runs native QPSK demapping and checks its gradients. See [CUDA builds and validation](docs/validation.md) for the GPU procedure.

## Experiments

- [Run moving transmitters on one or more GPUs](docs/network-scaling.md#resident-coverage) with `rt.Engine` from this checkout. Reuse a scene, change positions and powers, and stream direct or [mixed propagation maps](docs/network-scaling.md#mixed-coverage-profiles).
- [Queue independent coverage requests](docs/network-scaling.md#independent-coverage-requests) with `rt.EnginePool`, [mix grids and scenes](docs/network-scaling.md#mixed-coverage-profiles), [batch sampled maps continuously](docs/network-scaling.md#continuous-sampled-coverage) or [measure device groups and batch sizes](docs/network-scaling.md#choose-a-schedule-by-measurement) with `rt.EnginePool.tune`.
- [Manage sites and sectors](docs/network-api.md) on one scene, [reuse repeated sector edits](docs/network-api.md#repeat-a-deployment-with-different-powers), plot SINR differences and simulate long routes in time blocks. Build from this checkout for `sionna_rs.Network`.
- [Trace diffraction around corners](docs/diffraction.md), [search a city mesh](docs/diffraction.md#search-a-city-mesh) and [adapt the ray count per transmitter](docs/network-api.md#refine-sampling-independently-for-each-transmitter).
- [Map power through walls](docs/transmission.md) with polarization-aware reflection, thin-slab transmission and diffuse scattering on one grid.
- [Trace selected links](docs/sparse-paths.md) by transmitter and receiver name, including sites with different antenna arrays.
- [Resume a Monte Carlo sweep](docs/validation.md#resume-a-monte-carlo-sweep) with saved batch counts and PyTorch random states.
- [Compare multi-transmitter coverage](docs/multi-tx.md) by changing sites on one scene, mixing arrays and streaming serving power and interference across TX batches.
- [Run 10,000 transmitters on one GPU](docs/network-scaling.md) with tiled LoS coverage or [up to three interactions on a city mesh](docs/network-scaling.md#mixed-propagation-on-a-city-mesh). Build from this checkout for the new tiling behavior.
- [Plot scenes on Matplotlib axes](docs/visualization.md) or inspect propagation in 3D with the optional Rerun viewer.
- [Simulate moving users](docs/mobile-network.md) with per-step transmit powers, delayed handovers and traffic-dependent cell load.
- [Decode official Sionna LDPC transmissions](docs/ldpc-interop.md) through a PyTorch tensor boundary.

## Scope

All three parts of Sionna:

- **PHY**: link-level simulation: mapping, FEC (LDPC, polar), OFDM, MIMO, channel models
- **SYS**: system-level simulation: PHY abstraction, scheduling, link adaptation
- **RT**: ray tracing for radio propagation, producing channel impulse responses for PHY

## How it differs from Sionna

- A Python package for Python 3.12+ (`import sionna_rs`) that works on PyTorch tensors, with gradients that flow through PyTorch's autograd.
- The heavy work (decoders, detectors, channel generation, ray tracing, whole link simulations) runs in Rust on CPU and in fused CUDA kernels, written with [NVIDIA cuda-rust](https://github.com/NVIDIA/cuda-rust), on NVIDIA GPUs.
- Each algorithm has a plain, readable reference version that follows the maths; the fast kernels are tested against it.
- Its own API: **not** a drop-in replacement for Sionna. Results are checked against Sionna's numbers, not its function signatures.
- A public Rust API may come later.

## Licence

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).

sionna-rs is an unofficial project, not affiliated with or endorsed by NVIDIA. Its algorithms are derived from Sionna, which is also licensed under Apache 2.0.

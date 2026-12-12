# sionna-rs

A fast rewrite of [Sionna](https://github.com/NVlabs/sionna), NVIDIA's library for simulating wireless communication systems: a Python library whose engine is written in Rust and CUDA, the way NumPy's core is written in C. The goals are to be **faster** and **easier to read and change** than the original, while keeping its scope and its differentiability.

> **Status:** PHY, SYS, and RT complete (CPU and CUDA, validated against Sionna 2.2.1; zero Mitsuba/Dr.Jit/Sionna runtime dependency). See [docs/dev/porting-map.md](docs/dev/porting-map.md).

## What it will cover

All three parts of Sionna:

- **PHY**: link-level simulation: mapping, FEC (LDPC, polar), OFDM, MIMO, channel models
- **SYS**: system-level simulation: PHY abstraction, scheduling, link adaptation
- **RT**: ray tracing for radio propagation, producing channel impulse responses for PHY

## How it differs from Sionna

- A Python package for Python 3.12+ (`pip install sionna-rs`, `import sionna_rs`) that works on PyTorch tensors, with gradients that flow through PyTorch's autograd.
- The heavy work (decoders, detectors, channel generation, ray tracing, whole link simulations) runs in Rust on CPU and in fused CUDA kernels, written with [NVIDIA cuda-rust](https://github.com/NVIDIA/cuda-rust), on NVIDIA GPUs.
- Each algorithm has a plain, readable reference version that follows the maths; the fast kernels are tested against it.
- Its own API: **not** a drop-in replacement for Sionna. Results are checked against Sionna's numbers, not its function signatures.
- A public Rust API may come later.

## Licence

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).

sionna-rs is an unofficial project, not affiliated with or endorsed by NVIDIA. Its algorithms are derived from Sionna, which is also licensed under Apache 2.0.

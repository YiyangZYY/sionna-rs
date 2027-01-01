# Changelog

## 0.2.0 · Multi-transmitter networks

Version 0.2.0 brings the multi-TX workflow into the stable release. Reuse a
scene, change individual sectors, evaluate planar power and interference,
and follow moving receivers. See the [network guide](docs/network-api.md)
and [multi-TX examples](docs/multi-tx.md).

### Changes since the release candidate

- Stabilize SYS EESM at high linear SINR. Both inference and gradient paths shift active inputs before evaluating the exponential mean. This follows the analytic result where float32 Sionna 2.2.1 can underflow.
- Include a preview of [resident coverage](docs/network-scaling.md#resident-coverage) and [continuous batching](docs/network-scaling.md#continuous-sampled-coverage) in `rt.Engine` and `rt.EnginePool`. Multi-GPU and distributed execution remain experimental ahead of 0.3.
- Bundle CUDA kernels for both `sm_86` and `sm_89` in the experimental Linux GPU wheel. Both wheels require Python 3.12+ and `torch==2.15.0`. See the [installation steps](README.md#install-020).

- Reuse [repeated position, orientation and beam edits](docs/network-api.md#repeat-a-deployment-with-different-powers) in prepared sweeps. Use `edit_cache_bytes=0` to disable the additional gain storage.
- [Index finite edges](docs/diffraction.md#search-a-city-mesh) for large reflected diffraction searches and stream groups of accepted paths into planar maps.
- Fuse Lambertian polarization transfer in float32 CUDA inference for mixed transmission and diffuse scattering.
- Fuse plane crossings, cell indices and power weighting for float32 CUDA inference. Retain the PyTorch implementation for gradients.
- Cull finite mirror candidates before diffraction visibility queries.
- Batch same-array transmitters for [mixed planar propagation](docs/network-scaling.md#mixed-propagation-on-a-city-mesh). Share the Fresnel calculation across reflection, transmission and Lambertian scattering during inference.
- Enable [reflection before or after a diffraction](docs/diffraction.md#combine-a-reflection-with-a-diffraction) in dense and selected path queries and on planar maps with `reflected_diffraction=True`.
- Trace [single-wedge diffraction](docs/diffraction.md) on selected links, dense channels and planar maps, including optional open edges.
- Add [per-sector adaptive sampling](docs/network-api.md#refine-sampling-independently-for-each-transmitter) for planar coverage. Share Jones calculations across objects with the same material and batch diffuse polarizations.
- Retrace only the edited sectors when changing positions, bearings, downtilts or beams on planar maps. Use [time blocks](docs/mobile-network.md#process-a-long-route-in-time-blocks) to bound handover history storage.
- Combine [thin-slab transmission, specular and diffuse reflection](docs/transmission.md) on planar maps with the Jones model. The `seed` argument controls sampled diffuse directions.
- Add [Network](docs/network-api.md) for site and sector configuration, CSV import, coverage memory estimates, selective power sweeps and tiled handover simulation. Check configuration with `scene.validate()`.
- Add [sparse path queries](docs/sparse-paths.md) with per-transmitter arrays and [map comparisons](docs/visualization.md) on Matplotlib axes.
- **Numerical change** · Radio maps and direct trajectories now use normalized equal in-phase weights by default, following Sionna RT 2.2.1. To reproduce the previous multi-port element pattern, pass `precoding_vec="element"`. For multi-port specular maps without transmission use `refraction=False` and select `reflection_model="jones"` for dual polarization.

### Known limitations

The optional `PathSolver(diffuse_reflection=True)` path search truncates diffuse candidates. Increasing the ray count can reduce the estimated power. Do not use that branch for absolute power or convergence studies. The planar `RadioMapSolver` uses a separate algorithm. See [validation and limitations](docs/validation.md#ray-tracing).

## 0.2.0-rc.1 · Multi-transmitter and dynamic wireless networks

Python package version `0.2.0rc1`. This is a release candidate for evaluation.

### Added

- Reconfigure named transmitters on a shared scene, temporarily change deployments and reuse full maps for power sweeps.
- Mix site-specific arrays and beams. Stream best-server power, interference and SINR across batches with `output="coverage"`. Use full maps for per-site layers and gradients.
- Split transmitter rows across a PyTorch process group for coverage inference. The [scaling guide](docs/network-scaling.md) distinguishes the tested CPU configuration from planned multi-GPU validation.
- Select `reflection_model="jones"` with `refraction=False` on planar maps for single- and dual-polarized specular beams at the actual incidence angle.
- Evaluate moving receiver tracks with `rt.trajectory_rss` and simulate hysteresis, handovers and demand-limited airtime with `sys.simulate_mobility`.
- [Draw maps and paths](docs/visualization.md) on existing Matplotlib axes with `scene.preview` or export 3D recordings with the optional Rerun SDK.
- Resume Monte Carlo sweeps from saved batch boundaries and inspect error counts, stopping reasons and fixed-sample BLER intervals.
- Decode an official Sionna 5G LDPC transmission in the [interoperability example](docs/ldpc-interop.md).

### Fixes and upgrade notes

- QAM and OFDM links draw fresh batches by default. Seed the sweep for repeatable runs. Code relying on repeated inputs should supply the seed and offset explicitly.
- PUSCH CUDA Graph calls return independent outputs. Recheck memory and timing measurements from older builds.
- Corrected RT phase and polarization handling. CUDA launches reuse the precompiled kernels across different scene sizes, SYS configurations, convolutional and OSD code sizes and MIMO detector settings.
- The default reflected beam model remains scalar. Mesh maps support LoS only. Moving-user rates use idealized equal airtime and Shannon capacity. Ray intersections and discrete handover choices have no gradients.

### Installation and scope

Choose one Linux x86-64 wheel for Python 3.12+. This candidate pins `torch==2.15.0`. Install PyTorch from the [CPU index](https://download.pytorch.org/whl/cpu) or the [CUDA 13.2 index](https://download.pytorch.org/whl/cu132) before installing the wheel. CPU requires glibc 2.34 or newer. The experimental CUDA wheel requires glibc 2.39 or newer, a CUDA-enabled PyTorch and an `sm_86` GPU. The two wheels have the same distribution name and version. Install them in separate environments.

Download `SHA256SUMS` alongside your chosen wheel and verify it with `sha256sum -c --ignore-missing SHA256SUMS` from the download directory. Install the chosen file with `python -m pip install /path/to/file.whl`, then run `python -m sionna_rs.doctor` or `python -m sionna_rs.doctor --device cuda`.

See [validation](docs/validation.md), [multi-TX examples](docs/multi-tx.md), [mobility](docs/mobile-network.md) and the [roadmap](docs/roadmap.md). Multi-GPU NCCL validation is planned for 0.3.

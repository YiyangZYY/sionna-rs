# Release roadmap

These are planned milestones. The [validation notes](validation.md) describe current support.

## 0.2 · Multi-transmitter simulation (released)

The [0.2.0 release](../CHANGELOG.md) includes CPU and experimental CUDA wheels, streaming coverage across TX batches, per-site arrays, polarized reflections and [moving users](mobile-network.md). Multi-GPU APIs are available for evaluation.

## 0.3 · Multi-GPU simulation

- [Resident planar coverage](network-scaling.md#resident-coverage) supports direct paths and sampled Jones propagation with TX sharding. Use one process or an existing process group. Distributed engines [check scene and request consistency](network-scaling.md#distributed-input-checks) before reducing coverage.
- [Independent request scheduling](network-scaling.md#independent-coverage-requests) supports bounded admission, [mixed profiles and adaptive dispatch](network-scaling.md#mixed-coverage-profiles). [Startup calibration](network-scaling.md#choose-a-schedule-by-measurement) selects groups and batch capacity for a target concurrency. [Continuous batching](network-scaling.md#continuous-sampled-coverage) refills sampled frames between TX batches and adjusts to available GPU memory. Validate longer runs on dedicated GPUs.
- Compare NCCL results against the full single-device reference on uneven shards, ties, uncovered cells and weak interference. Record latency and peak memory per device.
- Use the [10,000-site single-GPU baseline](network-scaling.md) to validate multi-GPU coverage and measure scaling at fixed work.

## 0.4 · Wireless digital twins

- Connect georeferenced scenes, transmitter configurations and time-stamped measurements. Record coordinate systems, antenna settings and units.
- Calibrate material and transmitter parameters with bounded optimization. Report error on spatially independent validation routes.
- Replay changes to geometry, site state and trajectories. Compare observed and simulated coverage with shared color limits.

## 0.5 · Research infrastructure

- Record experiment settings, input versions, software, hardware, random streams and stopping rules.
- Build parameter sweeps and resumable runs on the [existing Monte Carlo checkpoints](validation.md#resume-a-monte-carlo-sweep).
- Support versioned datasets, paired algorithm comparisons, uncertainty estimates and exportable figures and tables.

Keep the numerical core usable independently of geospatial and experiment-management dependencies.

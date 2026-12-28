# Release roadmap

These are planned milestones. The [validation notes](validation.md) describe current support.

## 0.2 · Multi-transmitter simulation

Focus on reproducible CPU and single-GPU installs, correct power and interference across TX batches, per-site arrays, polarized reflections and [moving users](mobile-network.md). Keep existing CPU process-group checks for distributed coverage.

## 0.3 · Multi-GPU simulation

- Start with inference across transmitter shards on one host. Explicitly assign one GPU per process and check scene consistency before collective operations.
- Compare NCCL results against the full single-device reference on uneven shards, ties, uncovered cells and weak interference. Record latency and peak memory per device.
- Validate 10,000-site workloads with a reference that fits the device budget. Publish the conditions and limitations alongside the [scaling tests](network-scaling.md).

## 0.4 · Wireless digital twins

- Connect georeferenced scenes, transmitter configurations and time-stamped measurements. Record coordinate systems, antenna settings and units.
- Calibrate material and transmitter parameters with bounded optimization. Report error on spatially independent validation routes.
- Replay changes to geometry, site state and trajectories. Compare observed and simulated coverage with shared color limits.

## 0.5 · Research infrastructure

- Record experiment settings, input versions, software, hardware, random streams and stopping rules.
- Build parameter sweeps and resumable runs on the [existing Monte Carlo checkpoints](validation.md#resume-a-monte-carlo-sweep).
- Support versioned datasets, paired algorithm comparisons, uncertainty estimates and exportable figures and tables.

Keep the numerical core usable independently of geospatial and experiment-management dependencies.

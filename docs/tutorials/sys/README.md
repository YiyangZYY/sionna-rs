# SYS Tutorials

Sionna 2.2.1 SYS (System-Level) tutorials migrated to `sionna_rs.sys` and `sionna_rs.phy` (PyTorch + Rust/CUDA backend).

All 6 SYS tutorials below have been adapted to `sionna_rs.sys` / `sionna_rs.phy` (using `torch.nn.Module` and explicit `device` selection) and verified end-to-end on CUDA. Each notebook also ends with a self-contained **Benchmark: `sionna_rs.sys` vs. Native `sionna.sys` (Accuracy & Speed)** cell that compares numerical accuracy and runtime on identical inputs (automatically skipped if native `sionna` is not installed).

## Tutorials

- [HexagonalGrid.ipynb](HexagonalGrid.ipynb) — Hexagonal multi-cell grids, wraparound geometry, and 3GPP UT drops
- [PHY_Abstraction.ipynb](PHY_Abstraction.ipynb) — EESM effective SINR, BLER table interpolation, and `PHYAbstraction`
- [LinkAdaptation.ipynb](LinkAdaptation.ipynb) — Inner-loop (ILLA) and outer-loop (OLLA) link adaptation *(uses `sionna.rt` for ray-traced channel generation until `sionna_rs.rt` is ported)*
- [Power_Control.ipynb](Power_Control.ipynb) — 3GPP open-loop uplink power control and alpha-fair downlink power allocation
- [Scheduling.ipynb](Scheduling.ipynb) — Proportional-fair SU-MIMO scheduling (`PFSchedulerSUMIMO`)
- [End-to-End_Example.ipynb](End-to-End_Example.ipynb) — Full multi-cell system-level simulation combining topology, scheduling, power control, OLLA, and PHY abstraction

## Not Yet Migrated

- `SYS_Meets_RT.ipynb` — Centered on `sionna.rt` (Ray Tracing), which is not yet ported to `sionna-rs`.

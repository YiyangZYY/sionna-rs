# Validation plan for 10,000 transmitters and multi-GPU coverage

The [existing measurements](multi-tx.md#choosing-a-batch-size) cover 1,024 transmitters on one RTX 3080. Two CPU processes have exercised the distributed solver with Gloo. **Both the 10,000-site case and multi-GPU NCCL validation are pending.** The plan below covers static line-of-sight (LoS) inference. Reflections, gradients and mobility need separate measurements.

## 1. Capacity on one GPU

Keep the [street benchmark](../bench/rt/network.py) fixed at 3.5 GHz, four elements per transmitter, 30 dBm, seed 42 and 128 × 128 cells. Increase the site count from 1,024 through 4,096 to 10,000. This synthetic placement stresses the solver. It provides no evidence about the quality of a real deployment.

For float32, each full gain map costs `4 × sites × cells` bytes. The streaming solver keeps one gain batch of `4 × tx_batch_size × cells` bytes. Its persistent accumulator uses two float32 powers and one int64 index per cell.

| Grid | One full layer stack for 10,000 sites | One 128-site batch | Accumulator |
| --- | ---: | ---: | ---: |
| 128 × 128 | 625 MiB | 8 MiB | 0.25 MiB |
| 512 × 512 | 9.77 GiB | 128 MiB | 4 MiB |

These figures describe individual buffers. Budget separately for the scene and BVH, site metadata, beam weights, grid, RSS, steering tensors, reduction temporaries and runtime allocations. `cell_batch_size` limits LoS queries while the gain batch still spans every cell.

1. Start at 128 sites per batch and 4,096 cells per tile. Sweep 16, 64, 128 and 256 sites per batch. Record time spent configuring sites separately from solving. Reuse the same BVH and check its identity after moving or muting sites.
2. Compare every cell to the full result where it fits. The current benchmark builds a full reference on **each device**, even in distributed mode. For a larger grid, first design a separate reference pass that evaluates disjoint strips at the original cell centers, with all sites per strip. Assemble only the serving indices and metrics. Check strip boundaries against a small full grid before relying on this method.
3. Profile the streaming pass alone. Check allocation shapes for any `[sites, cells]` tensor. Investigate repeated per-site setup, small array groups and launch overhead before changing the scheduling policy.

## 2. NCCL on multiple GPUs

Use one process per GPU on one host. Bind the device by local rank before scene creation. Check that all ranks agree on ordered TX names, positions, powers, arrays, beams, geometry, grid and thermal noise. Each device must fit the replicated scene. Set a finite process-group timeout and retain the failing rank's logs if a collective stalls.

The existing [partition](../python/sionna_rs/rt/radio_map_solvers/transmitter_batches.py) assigns global row `i` to rank `i % world_size`. The [reduction](../python/sionna_rs/rt/radio_map_solvers/coverage.py) finds maximum RSS, selects the lowest winning global row, then sums interference excluding that winner. For float32 the three collective inputs total 16 bytes per cell per rank. Actual link traffic depends on the collective algorithm and interconnect.

Compare one, two and four GPUs at fixed total work, starting at 1,024 sites. Include uneven shards, more ranks than sites, tied winners on different ranks, interleaved array types, all sites muted and a weak interferer beside a strong server. Check that empty ranks enter every collective. Report per-rank work and collective time to expose imbalance. Combine the 10,000-site and NCCL cases only after each passes independently.

## Acceptance and reporting

- Require exact serving indices on every rank, including the lowest row on ties and `-1` without coverage. Compare RSS and interference in watts and linear SINR against the reference with `rtol=2e-5` and `atol=1e-14`. For the weak-interferer case also require a positive result and check against an explicit float64 sum of non-serving powers with zero absolute tolerance.
- Require completion within the recorded device budget, no full site-by-cell allocation during streaming and no collective timeout. Record out-of-memory failures and skipped configurations explicitly.
- Record commit, wheel, GPU model and count, interconnect, driver, PyTorch, CUDA and NCCL versions, seed, grid, batch sizes and dtype. After warm-up, synchronize and time at least five solves including the reductions. Report the median of the slowest rank per repeat and the largest incremental PyTorch peak across devices. Record total device memory use separately to capture the replicated scene and NCCL allocations.
- Compute speedup from single-GPU streaming time divided by distributed streaming time at the same workload and batch settings. Report correctness and speedup separately, including slowdowns.

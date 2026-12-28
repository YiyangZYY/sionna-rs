# Engineering review · 2026-12-27

## Decision

Keep the next milestone focused on reliable research results. Track configuration coverage, installed-wheel tests and independent comparisons. A completed source-file port does not establish parity for every option. The [validation guide](validation.md) records the supported cases and runnable examples.

## Follow-up measurements

The first [multi-transmitter implementation](multi-tx.md) adds LoS beam weights, batches transmitter queries over one shared scene and reuses gains across power settings. Three-site serving indices matched Sionna RT 2.2.1 in all 24 cells of the committed example. This is a small reference case. It does not establish equality for arbitrary environments.

On an RTX 3080 with PyTorch 2.15.0+cu132, the installed sm_86 wheel ran with the bundled compiler stand-in. The following measurements use four elements per site and a 128 × 128 street grid. Each pair passed the path gain comparison in `bench/rt/multi_tx.py`. The times are medians of five synchronized runs after warmup. The GPU was shared.

| TX count | Batch | Incremental peak PyTorch allocation | Median time |
|---:|---:|---:|---:|
| 32 | 32 | 68.7 MiB | 5.68 ms |
| 32 | 4 | 17.1 MiB | 11.14 ms |
| 128 | 128 | 274.2 MiB | 15.63 ms |
| 128 | 8 | 29.9 MiB | 23.97 ms |

These figures cover inference for the path gain map. Computing SINR, retaining gradients and exporting scene geometry need additional memory. Keep the full batch when it fits and latency matters. Reduce the batch size when working memory limits the scene.

The [3D recording](visualization.md) and [LDPC interoperability](ldpc-interop.md) examples also ran locally. The former was checked by reading the file back without a GUI. The latter compares tensor outputs using identical code parameters in the two libraries.

## Experiments to repeat

| Previous experiment | What could change | How to rerun |
|---|---|---|
| `sim_ber` with a directly supplied QAM or OFDM link | Repeated source bits could inflate the apparent sample count. QAM noise also repeated. | Set the sweep seed once and inspect per-point counts. Explicit seed and offset replay is retained. |
| BER/BLER with both a count limit and a rate threshold | The sweep could continue after meeting its rate target. | Check `stats.status` and exclude `NOT_RUN` points. |
| Consecutive PUSCH CUDA Graph calls retaining earlier results | A later slot could overwrite earlier tensors. | Check returned tensors after another call. Include the copy cost in the timing. |
| Dual-polarized arrays or normalized MIMO responses | Antenna order and the relative power of orthogonal polarizations differed from Sionna RT. | Compare complex values by antenna index, including weak and null components. |
| CIR with normalized delays | Previous responses retained absolute propagation phase. | Compare complex coefficients against a common delay reference per link. |
| Paths reflecting from moving objects | Earlier Doppler included only the transmitter and receiver. | For a 3.5 GHz, 45-degree reflection and a surface approaching at 2 m/s, the contribution is about 33.02 Hz. |
| Low-level `trace_sb_chains` on CPU | All triangle hits were reported as index zero. The full CPU path solver uses a separate routine. | Check the packed BVH triangle indices against CUDA for both faces of the test reflector. |
| Radio maps relying on a precoder, diffuse reflection or mesh bounces | Some requested effects were silently omitted. | Restrict experiments to supported models or use the reference solver. Multi-element TX maps here still omit coherent array gain. |

## Original experiments and remaining checks

| Priority | Scope | Acceptance evidence |
|---|---|---|
| 1 | **RT** — Coherent TX weighting on LoS maps, followed by reflected paths | Match the single-element limit, analytical array broadside gain and a null. Compare a rotated MIMO scene against Sionna RT, test gradients with finite differences and measure peak memory on a tiled map. |
| 2 | **PHY** — Checkpoint and resume long Monte Carlo runs | After a forced interruption, restore all generator states and sample counters. Require bit-exact agreement with uninterrupted runs on a fixed device. Reject changed configurations. Compare merged integer counts over disjoint ranges. |
| 3 | **SYS** — Compare the fused CPU slot loop with the individual scheduling, power and link-adaptation blocks | Record per-slot resource allocations, power, MCS, ACK and throughput on identical inputs. Measure host transfers separately before choosing GPU work. |
| 4 | **Interoperability** — Connect one official 5G LDPC encoder to a native decoder | Keep the official encoder unmodified. Check rate matching, redundancy versions, soft outputs, hard decisions and unsupported options. Benchmark against eager and compiled PyTorch where supported. |
| 5 | **Distribution** — Validate more architectures and PyTorch versions | Separate wheel installation, precompiled cache coverage and physical GPU testing. Record skips, driver versions, platform tags and generated artifacts for each target. |

For comparison, the upstream [Sionna 2.2.1 sweep](https://github.com/NVlabs/sionna/blob/v2.2.1/src/sionna/phy/utils/misc.py) exposes counters to a callback. Returning the counters, stop reasons and fixed-sample BLER intervals directly lets the same run support a later audit. The [upstream radio map solver](https://github.com/NVlabs/sionna-rt/blob/v2.2.1/src/sionna/rt/radio_map_solvers/radio_map_solver.py) already supports precoding. That item closes a gap in this implementation.

## First upstream proposal

Offer an opt-in way to distinguish a measured zero from a skipped point in `sim_ber`. The following CPU example reproduced the ambiguity with Sionna 2.2.1. It uses a deterministic identity link to exercise early stopping.

```python
import torch
from sionna.phy.utils import sim_ber as upstream
from sionna_rs.phy.utils import sim_ber

def trial(batch_size, ebno_db):
    bits = torch.zeros(batch_size, 4, device=ebno_db.device)
    return bits, bits.clone()

args = dict(batch_size=128, max_mc_iter=20, verbose=False, device="cpu")
a, b = upstream(trial, [0., 1.], **args)
x, y, stats = sim_ber(trial, [0., 1.], **args, return_stats=True)
assert torch.equal(a, x) and torch.equal(b, y)
assert b.tolist() == [0., 0.]
assert stats.nb_blocks.tolist() == [2560, 0]
print(stats.status)  # NO_ERRORS, NOT_RUN
```

Keep an upstream change small enough to work in pure Python with the existing Sionna accumulator. Preserve the default return signature, callback semantics, device and dtype. Test the two zeros above, count limits, callback termination and interrupted runs. Treat interval estimation as a separate topic so its assumptions can be reviewed independently.

Before submitting, check for related work on the current branch and rerun the example. The [Sionna contribution guide](https://github.com/NVlabs/sionna/blob/main/CONTRIBUTING.md) asks contributors to open an issue for enhancements and requires tests as appropriate, linting, license headers on new files and signed-off commits.

"""The demapper in Sionna 2.2.1 and in sionna-rs, on the same GPU.

Times the LLRs alone and the LLRs with their gradients (`llr.sum().backward()`),
for 16- and 64-QAM with both methods, at a small and a large batch. Times are
wall-clock per call, averaged over many calls with one synchronisation at the
end: on WSL2, CUDA events miss the CPU time spent launching.

    python bench/phy/mapping.py
"""

import time

import torch
from sionna.phy.mapping import Demapper as SionnaDemapper

from sionna_rs.phy.mapping import Demapper

SIZES = [(1, 1024), (64, 16384)]  # (batch, symbols per row)


def time_us(fn, reps):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / reps * 1e6


def bench(make, y, no, backward):
    demapper = make()
    y = y.clone().requires_grad_(backward)

    def step():
        llr = demapper(y, no)
        if backward:
            llr.sum().backward()

    reps = 2000 if y.numel() < 10**5 else 50
    return time_us(step, reps)


print(f"{torch.cuda.get_device_name()}, torch {torch.__version__}\n")
print(f"{'case':<26}{'pass':<10}{'Sionna µs':>12}{'sionna-rs µs':>14}{'speed-up':>10}")
for k in (4, 6):
    for method in ("app", "maxlog"):
        for batch, n in SIZES:
            y = torch.randn(batch, n, dtype=torch.complex64, device="cuda")
            no = torch.tensor(0.1, device="cuda")
            for backward in (False, True):
                theirs = bench(lambda: SionnaDemapper(method, "qam", k, device="cuda:0"),
                               y, no, backward)
                ours = bench(lambda: Demapper(method, "qam", k, device="cuda"), y, no, backward)
                case = f"{2**k}-QAM {method}, {batch}x{n}"
                which = "fwd+bwd" if backward else "fwd"
                print(f"{case:<26}{which:<10}{theirs:>12.1f}{ours:>14.1f}{theirs / ours:>9.1f}x")

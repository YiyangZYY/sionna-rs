"""The MIMO detectors in Sionna 2.2.1 and in sionna-rs, on the same GPU.

Times one forward call of each detector on `batch` independent received
vectors, at a small and a large batch. The inputs are a random Rayleigh
channel, random QAM symbols and white noise; the times do not depend on the
values. Times are wall-clock per call, averaged over many calls with one
synchronisation at the end: on WSL2, CUDA events miss the CPU time spent
launching.

    python bench/phy/mimo.py
"""

import time

import torch
import sionna.phy.mimo as theirs

import sionna_rs.phy.mimo as ours

BATCHES = (1024, 16384)
NO = 0.1


def time_ms(fn, reps):
    with torch.no_grad():
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / reps * 1e3


def inputs(batch, num_rx, num_tx, num_bits):
    """`y = H x + n` with `[batch, num_rx]` `y`, `[batch, num_rx, num_tx]` `H`, and `s = NO I`."""
    g = torch.Generator(device="cuda").manual_seed(0)

    def crandn(*shape):
        return torch.randn(*shape, dtype=torch.complex64, device="cuda", generator=g)

    side = 2 ** (num_bits // 2)
    levels = torch.arange(side, device="cuda") * 2.0 - (side - 1)
    re = levels[torch.randint(side, (batch, num_tx), device="cuda", generator=g)]
    im = levels[torch.randint(side, (batch, num_tx), device="cuda", generator=g)]
    x = torch.complex(re, im) / (2 * (side**2 - 1) / 3) ** 0.5
    h = crandn(batch, num_rx, num_tx)
    y = (h @ x.unsqueeze(-1)).squeeze(-1) + NO**0.5 * crandn(batch, num_rx)
    s = (NO * torch.eye(num_rx, dtype=torch.complex64, device="cuda")).expand(batch, -1, -1)
    return y, h, s.contiguous()


# (name, num_rx, num_tx, bits per symbol, factory(module, device), extra call args)
CASES = [
    ("LMMSE linear", 4, 4, 4,
     lambda m, d: m.LinearDetector("lmmse", "bit", "app", "qam", 4, device=d), False),
    ("ML app", 4, 2, 4,
     lambda m, d: m.MaximumLikelihoodDetector("bit", "app", 2, "qam", 4, device=d), False),
    ("ML maxlog", 4, 4, 2,
     lambda m, d: m.MaximumLikelihoodDetector("bit", "maxlog", 4, "qam", 2, device=d), False),
    ("K-best K=16", 4, 4, 4,
     lambda m, d: m.KBestDetector("bit", 4, 16, "qam", 4, device=d), False),
    ("EP l=10", 8, 8, 4,
     lambda m, d: m.EPDetector("bit", 4, l=10, device=d), False),
    ("MMSE-PIC 2 iter", 4, 4, 4,
     lambda m, d: m.MMSEPICDetector("bit", "maxlog", 2, "qam", 4, device=d), True),
]


print(f"{torch.cuda.get_device_name()}, torch {torch.__version__}\n")
print(f"{'detector':<18}{'size':<16}{'batch':>7}{'Sionna ms':>12}{'sionna-rs ms':>14}{'speed-up':>10}")
for name, num_rx, num_tx, k, make, with_prior in CASES:
    for batch in BATCHES:
        y, h, s = inputs(batch, num_rx, num_tx, k)
        prior = torch.zeros(batch, num_tx, k, device="cuda")
        args = (y, h, s, prior) if with_prior else (y, h, s)
        det_theirs, det_ours = make(theirs, "cuda:0"), make(ours, "cuda")
        reps = 50 if batch < 10**4 else 10
        t_theirs = time_ms(lambda: det_theirs(*args), reps)
        t_ours = time_ms(lambda: det_ours(*args), reps)
        size = f"{num_rx}x{num_tx} {2**k}-QAM"
        print(f"{name:<18}{size:<16}{batch:>7}{t_theirs:>12.2f}{t_ours:>14.2f}{t_theirs / t_ours:>9.1f}x")

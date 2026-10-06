"""5G LDPC decoding on CPU: Sionna 2.2.1, sionna-rs's PyTorch path and its Rust
engine, on the same machine.

Decodes noisy codewords of two codes with the default decoder (boxplus-phi,
20 iterations, single precision) and with min-sum, at a small and a large
batch. Each decoder is built once; times are wall-clock per call, averaged
over several calls. The GPU has no kernel yet; it comes next.

    python bench/phy/fec/ldpc.py
"""

import os
import time

import torch
from sionna.phy.fec.ldpc import LDPC5GDecoder as SionnaDecoder
from sionna.phy.fec.ldpc import LDPC5GEncoder as SionnaEncoder

from sionna_rs.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder

CODES = [(500, 1000), (4000, 6000)]  # (k, n)
BATCHES = [8, 256]


def time_ms(fn, reps):
    for _ in range(3):  # first calls set up thread pools and caches
        fn()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - start) / reps * 1e3


def pytorch_path(**options):
    """A callback that changes nothing sends the decoder down the PyTorch path."""
    return options | {"c2v_callbacks": [lambda m, it: m]}


print(f"CPU, {os.cpu_count()} threads, torch {torch.__version__} "
      f"({torch.get_num_threads()} threads)\n")
print(f"{'code':<14}{'rule':<13}{'batch':>6}{'Sionna ms':>11}{'PyTorch ms':>12}"
      f"{'Rust ms':>9}{'vs Sionna':>11}")
for k, n in CODES:
    enc = LDPC5GEncoder(k, n)
    sionna_enc = SionnaEncoder(k, n, device="cpu")
    for rule in ("boxplus-phi", "minsum"):
        options = {"cn_update": rule, "num_iter": 20}
        for batch in BATCHES:
            u = torch.randint(0, 2, (batch, k)).float()
            llr = 2 * (2 * enc(u) - 1) + 1.5 * torch.randn(batch, n)
            reps = max(1, 2000 // batch)
            decoders = (SionnaDecoder(sionna_enc, device="cpu", **options),
                        LDPC5GDecoder(enc, **pytorch_path(**options)),
                        LDPC5GDecoder(enc, **options))
            theirs, pytorch, rust = (time_ms(lambda d=d: d(llr), reps) for d in decoders)
            print(f"{f'({n}, {k})':<14}{rule:<13}{batch:>6}{theirs:>11.1f}{pytorch:>12.1f}"
                  f"{rust:>9.1f}{theirs / rust:>10.1f}x")

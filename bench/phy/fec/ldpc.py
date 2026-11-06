"""5G LDPC decoding and encoding: Sionna 2.2.1, sionna-rs's PyTorch path and
its Rust engine, on the same machine, on CPU and on the GPU.

Decodes noisy codewords of two codes with the default decoder (boxplus-phi,
20 iterations, single precision) and with min-sum, at a small and a large
batch. Each decoder is built once; times are wall-clock per call, averaged
over as many calls as fit in `BUDGET_S`, with the GPU synchronised around each
call. A cell is therefore bounded however slow the decoder is. The encoder
(PyTorch only, no engine) is timed the same way after the decoders.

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
BUDGET_S = 2.0  # how long to spend timing one decoder
MAX_REPS = 200


def time_ms(fn, device="cpu"):
    """Milliseconds per call, averaged over as many calls as `BUDGET_S` allows.

    One timed call sets the rep count, so a decoder that takes a second a call
    is measured a few times and a fast one many times.
    """
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    for _ in range(2):  # first calls set up thread pools, caches and kernels
        fn()
    sync()

    start = time.perf_counter()
    fn()
    sync()
    once = time.perf_counter() - start
    reps = min(MAX_REPS, max(1, int(BUDGET_S / max(once, 1e-6))))

    start = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    return (time.perf_counter() - start) / reps * 1e3


def pytorch_path(**options):
    """A callback that changes nothing sends the decoder down the PyTorch path."""
    return options | {"c2v_callbacks": [lambda m, it: m]}


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

print(f"CPU, {os.cpu_count()} threads, torch {torch.__version__} "
      f"({torch.get_num_threads()} threads)")
if "cuda" in DEVICES:
    print(f"GPU, {torch.cuda.get_device_name(0)}")
for device in DEVICES:
    print(f"\n{device}\n")
    print(f"{'code':<14}{'rule':<13}{'batch':>6}{'Sionna ms':>11}{'PyTorch ms':>12}"
          f"{'Rust ms':>9}{'vs Sionna':>11}")
    for k, n in CODES:
        enc = LDPC5GEncoder(k, n, device=device)
        # Sionna takes "cuda:0" but not "cuda".
        sionna_device = "cuda:0" if device == "cuda" else device
        sionna_enc = SionnaEncoder(k, n, device=sionna_device)
        for rule in ("boxplus-phi", "minsum"):
            options = {"cn_update": rule, "num_iter": 20, "device": device}
            for batch in BATCHES:
                u = torch.randint(0, 2, (batch, k), device=device).float()
                llr = 2 * (2 * enc(u) - 1) + 1.5 * torch.randn(batch, n, device=device)
                decoders = (SionnaDecoder(sionna_enc, **options | {"device": sionna_device}),
                            LDPC5GDecoder(enc, **pytorch_path(**options)),
                            LDPC5GDecoder(enc, **options))
                theirs, pytorch, rust = (time_ms(lambda d=d: d(llr), device)
                                         for d in decoders)
                print(f"{f'({n}, {k})':<14}{rule:<13}{batch:>6}{theirs:>11.1f}{pytorch:>12.1f}"
                      f"{rust:>9.1f}{theirs / rust:>10.1f}x")

for device in DEVICES:
    print(f"\n{device}, encoder\n")
    print(f"{'code':<14}{'batch':>6}{'Sionna ms':>11}{'sionna-rs ms':>14}{'vs Sionna':>11}")
    sionna_device = "cuda:0" if device == "cuda" else device
    for k, n in CODES:
        enc = LDPC5GEncoder(k, n, device=device)
        sionna_enc = SionnaEncoder(k, n, device=sionna_device)
        for batch in BATCHES:
            u = torch.randint(0, 2, (batch, k), device=device).float()
            theirs, ours = (time_ms(lambda e=e: e(u), device) for e in (sionna_enc, enc))
            print(f"{f'({n}, {k})':<14}{batch:>6}{theirs:>11.2f}{ours:>14.2f}"
                  f"{theirs / ours:>10.1f}x")

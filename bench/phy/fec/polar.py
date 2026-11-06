"""5G Polar decoding and encoding: Sionna 2.2.1 vs sionna-rs on the GPU
(decoders in Rust/CUDA, the encoder in PyTorch).

    python bench/phy/fec/polar.py
"""

import time

import torch
from sionna.phy.fec.polar import Polar5GDecoder as SionnaDecoder
from sionna.phy.fec.polar import Polar5GEncoder as SionnaEncoder

from sionna_rs.phy.fec.polar import Polar5GDecoder, Polar5GEncoder

CODES = [(40, 160), (100, 256)]  # (k, n)
BATCHES = [8, 64, 256]


def time_ms(fn, reps=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / reps * 1e3


if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU required")

print(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}\n")
print(f"{'code':<12}{'dec':<8}{'batch':>6}{'Sionna ms':>11}{'Rust ms':>10}{'vs Sionna':>11}")
for k, n in CODES:
    enc = Polar5GEncoder(k, n, device="cuda")
    s_enc = SionnaEncoder(k, n, device="cuda:0")
    for dec_type in ("SC", "SCL", "BP"):
        s_dec = SionnaDecoder(s_enc, dec_type=dec_type, list_size=8, num_iter=20, device="cuda:0")
        r_dec = Polar5GDecoder(enc, dec_type=dec_type, list_size=8, num_iter=20, device="cuda")
        for batch in BATCHES:
            u = torch.randint(0, 2, (batch, k), device="cuda").float()
            llr = 2.0 * (2.0 * enc(u) - 1.0) + 1.5 * torch.randn(batch, n, device="cuda")
            t_s = time_ms(lambda: s_dec(llr))
            t_r = time_ms(lambda: r_dec(llr))
            print(f"{f'({n}, {k})':<12}{dec_type:<8}{batch:>6}{t_s:>11.2f}{t_r:>10.2f}{t_s / t_r:>10.1f}x")

print(f"\n{'code':<12}{'encoder':<8}{'batch':>6}{'Sionna ms':>11}{'ours ms':>10}{'vs Sionna':>11}")
for k, n in CODES:
    enc = Polar5GEncoder(k, n, device="cuda")
    s_enc = SionnaEncoder(k, n, device="cuda:0")
    for batch in BATCHES:
        u = torch.randint(0, 2, (batch, k), device="cuda").float()
        t_s = time_ms(lambda: s_enc(u))
        t_r = time_ms(lambda: enc(u))
        print(f"{f'({n}, {k})':<12}{'5G':<8}{batch:>6}{t_s:>11.2f}{t_r:>10.2f}"
              f"{t_s / t_r:>10.1f}x")

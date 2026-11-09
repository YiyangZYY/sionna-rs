"""Convolutional and Turbo encoding/decoding: Sionna 2.2.1 vs sionna-rs on GPU.

    python bench/phy/fec/conv.py
"""

import time

import torch
from sionna.phy.fec.conv import BCJRDecoder as SionnaBCJR
from sionna.phy.fec.conv import ConvEncoder as SionnaConvEncoder
from sionna.phy.fec.conv import ViterbiDecoder as SionnaViterbi
from sionna.phy.fec.turbo import TurboDecoder as SionnaTurboDecoder
from sionna.phy.fec.turbo import TurboEncoder as SionnaTurboEncoder

from sionna_rs.phy.fec.conv import BCJRDecoder, ConvEncoder, ViterbiDecoder
from sionna_rs.phy.fec.turbo import TurboDecoder, TurboEncoder

BATCHES = [8, 64, 256]


def time_ms(fn, reps=15):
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
print(f"{'block':<24}{'batch':>6}{'Sionna ms':>11}{'ours ms':>10}{'vs Sionna':>11}")

k = 128
s_enc = SionnaConvEncoder(rate=1 / 2, constraint_length=4, rsc=True, terminate=True, device="cuda:0")
r_enc = ConvEncoder(rate=1 / 2, constraint_length=4, rsc=True, terminate=True, device="cuda")
s_vit = SionnaViterbi(encoder=s_enc, device="cuda:0")
r_vit = ViterbiDecoder(encoder=r_enc, device="cuda")
s_bcjr = SionnaBCJR(encoder=s_enc, algorithm="log", hard_out=False, device="cuda:0")
r_bcjr = BCJRDecoder(encoder=r_enc, algorithm="log", hard_out=False, device="cuda")

for batch in BATCHES:
    u = torch.randint(0, 2, (batch, k), device="cuda").float()
    cw = r_enc(u)
    llr = 2.0 * (2.0 * cw - 1.0) + 1.5 * torch.randn_like(cw)
    for name, s_fn, r_fn in [
        ("ConvEncoder(K=4,128)", lambda: s_enc(u), lambda: r_enc(u)),
        ("Viterbi(K=4,128)", lambda: s_vit(llr), lambda: r_vit(llr)),
        ("BCJR-log(K=4,128)", lambda: s_bcjr(llr), lambda: r_bcjr(llr)),
    ]:
        t_s = time_ms(s_fn)
        t_r = time_ms(r_fn)
        print(f"{name:<24}{batch:>6}{t_s:>11.2f}{t_r:>10.2f}{t_s / t_r:>10.1f}x")

s_tenc = SionnaTurboEncoder(rate=1 / 3, constraint_length=4, terminate=True, device="cuda:0")
r_tenc = TurboEncoder(rate=1 / 3, constraint_length=4, terminate=True, device="cuda")
s_tdec = SionnaTurboDecoder(s_tenc, num_iter=4, algorithm="maxlog", device="cuda:0")
r_tdec = TurboDecoder(r_tenc, num_iter=4, algorithm="maxlog", device="cuda")

for batch in BATCHES:
    u = torch.randint(0, 2, (batch, k), device="cuda").float()
    cw = r_tenc(u)
    llr = 2.0 * (2.0 * cw - 1.0) + 1.5 * torch.randn_like(cw)
    for name, s_fn, r_fn in [
        ("TurboEncoder(128)", lambda: s_tenc(u), lambda: r_tenc(u)),
        ("TurboDecoder(128,4it)", lambda: s_tdec(llr), lambda: r_tdec(llr)),
    ]:
        t_s = time_ms(s_fn)
        t_r = time_ms(r_fn)
        print(f"{name:<24}{batch:>6}{t_s:>11.2f}{t_r:>10.2f}{t_s / t_r:>10.1f}x")

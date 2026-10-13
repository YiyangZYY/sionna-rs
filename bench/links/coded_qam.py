"""Coded-QAM over AWGN link benchmark: Sionna 2.2.1 vs sionna-rs on the GPU.

    python bench/links/coded_qam.py
"""

import time

import torch
from sionna.phy.channel import AWGN as SionnaAWGN
from sionna.phy.fec.ldpc import LDPC5GDecoder as SionnaLDPC5GDecoder
from sionna.phy.fec.ldpc import LDPC5GEncoder as SionnaLDPC5GEncoder
from sionna.phy.mapping import BinarySource, Constellation, Demapper, Mapper
from sionna.phy.utils import ebnodb2no

from sionna_rs.links import CodedQAMLink

CASES = [
    # (k, n, num_bits_per_symbol)
    (500, 1000, 4),
    (4000, 6000, 4),
    (4000, 6000, 6),
]
BATCHES = [64, 256]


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
print(f"{'code':<14}{'mod':<8}{'batch':>6}{'Sionna ms':>11}{'sionna-rs':>11}{'vs Sionna':>11}")

for k, n, nbps in CASES:
    s_src = BinarySource(device="cuda:0")
    s_enc = SionnaLDPC5GEncoder(k, n, device="cuda:0")
    s_const = Constellation("qam", nbps, device="cuda:0")
    s_map = Mapper(constellation=s_const, device="cuda:0")
    s_awgn = SionnaAWGN(device="cuda:0")
    s_demap = Demapper("app", constellation=s_const, device="cuda:0")
    s_dec = SionnaLDPC5GDecoder(s_enc, num_iter=20, device="cuda:0")
    no = ebnodb2no(3.0, nbps, k / n)

    r_link = CodedQAMLink(k=k, n=n, num_bits_per_symbol=nbps, fec="ldpc", num_iter=20, device="cuda")

    for batch in BATCHES:
        def run_sionna(b=batch):
            u = s_src([b, k])
            c = s_enc(u)
            x = s_map(c)
            y = s_awgn(x, no)
            llr = s_demap(y, no)
            return u, s_dec(llr)

        t_s = time_ms(run_sionna)
        t_r = time_ms(lambda b=batch: r_link(b, 3.0, seed=42, offset=0))
        print(f"{f'({n}, {k})':<14}{f'{1 << nbps}-QAM':<8}{batch:>6}{t_s:>11.2f}{t_r:>11.2f}"
              f"{t_s / t_r:>10.1f}x")

"""Coded-QAM link benchmark over AWGN and Rayleigh fading: Sionna 2.2.1 vs
sionna-rs on the GPU.

Over Rayleigh, Sionna runs `FlatFadingChannel` (one gain per symbol), then
equalises and demaps, as in `tools/fixtures/links/coded_qam.py`.

    python bench/links/coded_qam.py
"""

import time

import torch
from sionna.phy.channel import AWGN as SionnaAWGN
from sionna.phy.channel import FlatFadingChannel as SionnaFlatFadingChannel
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
CHANNELS = {"awgn": 3.0, "rayleigh": 6.0}  # channel: Eb/N0 in dB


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
print(f"{'channel':<10}{'code':<14}{'mod':<8}{'batch':>6}{'Sionna ms':>11}{'sionna-rs':>11}"
      f"{'vs Sionna':>11}")

for channel, ebno_db in CHANNELS.items():
    for k, n, nbps in CASES:
        s_src = BinarySource(device="cuda:0")
        s_enc = SionnaLDPC5GEncoder(k, n, device="cuda:0")
        s_const = Constellation("qam", nbps, device="cuda:0")
        s_map = Mapper(constellation=s_const, device="cuda:0")
        s_awgn = SionnaAWGN(device="cuda:0")
        s_fading = SionnaFlatFadingChannel(1, 1, return_channel=True, device="cuda:0")
        s_demap = Demapper("app", constellation=s_const, device="cuda:0")
        s_dec = SionnaLDPC5GDecoder(s_enc, num_iter=20, device="cuda:0")
        no = ebnodb2no(ebno_db, nbps, k / n)

        r_link = CodedQAMLink(k=k, n=n, num_bits_per_symbol=nbps, fec="ldpc", num_iter=20,
                              channel=channel, device="cuda")

        def receive(x):
            if channel == "awgn":
                return s_demap(s_awgn(x, no), no)
            y, h = s_fading(x.reshape(-1, 1), no)
            y, h = y.reshape(x.shape), h.reshape(x.shape)
            return s_demap(y / h, no / h.abs() ** 2)

        for batch in BATCHES:
            def run_sionna(b=batch):
                u = s_src([b, k])
                return u, s_dec(receive(s_map(s_enc(u))))

            t_s = time_ms(run_sionna)
            t_r = time_ms(lambda b=batch: r_link(b, ebno_db, seed=42, offset=0))
            print(f"{channel:<10}{f'({n}, {k})':<14}{f'{1 << nbps}-QAM':<8}{batch:>6}"
                  f"{t_s:>11.2f}{t_r:>11.2f}{t_s / t_r:>10.1f}x")

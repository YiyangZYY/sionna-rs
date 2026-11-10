"""Ordered-statistics decoding (OSD): Sionna 2.2.1 vs sionna-rs on GPU.

    python bench/phy/fec/linear.py
"""

import time

import torch
from sionna.phy.fec.linear import OSDecoder as SionnaOSDecoder

from sionna_rs.phy.fec.coding import load_parity_check_examples
from sionna_rs.phy.fec.linear import OSDecoder

BATCHES = [8, 64, 256]


def time_ms(fn, reps=10):
    for _ in range(2):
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
print(f"{'code':<18}{'t':>3}{'batch':>6}{'Sionna ms':>11}{'ours ms':>10}{'vs Sionna':>11}")

for pcm_id, name, orders in [(1, "BCH(63,45)", (0, 1, 2)), (3, "LDPC(100,50)", (0, 1))]:
    pcm, k, n, _ = load_parity_check_examples(pcm_id)
    for t in orders:
        s_dec = SionnaOSDecoder(pcm, t=t, is_pcm=True, device="cuda:0")
        r_dec = OSDecoder(pcm, t=t, is_pcm=True, device="cuda")
        for batch in BATCHES:
            llr = torch.randn(batch, n, device="cuda")
            t_s = time_ms(lambda: s_dec(llr))
            t_r = time_ms(lambda: r_dec(llr))
            print(f"{name:<18}{t:>3}{batch:>6}{t_s:>11.2f}{t_r:>10.2f}{t_s / t_r:>10.1f}x")

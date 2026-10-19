"""Benchmark `links/coded_ofdm` (5G LDPC + QAM + OFDM over 3GPP TDL-A) vs Sionna 2.2.1."""

import time

import numpy as np
import torch

from sionna_rs.links import CodedOFDMLink
from sionna_rs.phy.channel.tr38901 import TDL
from sionna_rs.phy.ofdm import ResourceGrid


def bench_gpu(fn, warmup=5, reps=25):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


def main():
    from sionna.phy.channel import OFDMChannel
    from sionna.phy.channel.tr38901 import TDL as SionnaTDL
    from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
    from sionna.phy.mapping import Constellation, Demapper, Mapper
    from sionna.phy.ofdm import RemoveNulledSubcarriers, ResourceGrid as SionnaRG, ResourceGridMapper
    from sionna.phy.utils import ebnodb2no

    assert torch.cuda.is_available(), "GPU required"
    dev = "cuda:0"
    print(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}\n")
    print(f"{'grid (S x F)':<14}{'mod':<9}{'batch':>6}{'Sionna ms':>11}{'sionna-rs':>11}{'vs Sionna':>11}")

    cases = [
        (14, 64, (5, 6), 4, 64),
        (14, 64, (5, 6), 4, 256),
        (14, 128, (6, 6), 4, 64),
        (14, 128, (6, 6), 4, 256),
        (14, 128, (6, 6), 6, 64),
        (14, 128, (6, 6), 6, 256),
    ]

    for num_ofdm, fft_size, gc, m, batch in cases:
        # sionna-rs
        rg_rs = ResourceGrid(
            num_ofdm_symbols=num_ofdm, fft_size=fft_size, subcarrier_spacing=30e3,
            cyclic_prefix_length=6, num_guard_carriers=gc, dc_null=True, device=dev,
        )
        tdl_rs = TDL(model="A", delay_spread=300e-9, carrier_frequency=3.5e9,
                     min_speed=3.0, max_speed=3.0, device=dev)
        link_rs = CodedOFDMLink(rg_rs, tdl_rs, num_bits_per_symbol=m, coderate=0.5,
                                fec="ldpc", num_iter=20, device=dev)
        t_rs = bench_gpu(lambda: link_rs(batch, ebno_db=6.0, seed=1))

        # Sionna 2.2.1
        rg_s = SionnaRG(
            num_ofdm_symbols=num_ofdm, fft_size=fft_size, subcarrier_spacing=30e3,
            cyclic_prefix_length=6, num_guard_carriers=gc, dc_null=True, device=dev,
        )
        n = rg_s.num_data_symbols * m
        k = n // 2
        enc = LDPC5GEncoder(k, n, device=dev)
        dec = LDPC5GDecoder(enc, cn_update="boxplus-phi", num_iter=20, device=dev)
        const = Constellation("qam", m, device=dev)
        mapper = Mapper(constellation=const, device=dev)
        rg_mapper = ResourceGridMapper(rg_s, device=dev)
        rem_null = RemoveNulledSubcarriers(rg_s, device=dev)
        demapper = Demapper("app", constellation=const, device=dev)
        tdl_s = SionnaTDL(model="A", delay_spread=300e-9, carrier_frequency=3.5e9,
                          min_speed=3.0, max_speed=3.0, device=dev)
        ch = OFDMChannel(tdl_s, rg_s, return_channel=True, device=dev)
        no = ebnodb2no(6.0, m, k / n, resource_grid=rg_s)

        @torch.no_grad()
        def run_sionna():
            b = torch.randint(0, 2, (batch, k), dtype=torch.float32, device=dev)
            c = enc(b)
            x = mapper(c).reshape(batch, 1, 1, rg_s.num_data_symbols)
            y, h = ch(rg_mapper(x), no)
            y_eff = rem_null(y)
            h_eff = rem_null(h[:, :, :, 0, 0, :, :])
            x_hat = y_eff / h_eff
            no_eff = no / h_eff.abs().square().clamp_min(1e-12)
            llr = demapper(x_hat.reshape(batch, -1), no_eff.reshape(batch, -1))
            return dec(llr)

        t_s = bench_gpu(run_sionna)
        mod_name = {2: "QPSK", 4: "16-QAM", 6: "64-QAM", 8: "256-QAM"}[m]
        print(f"{f'{num_ofdm}x{fft_size}':<14}{mod_name:<9}{batch:>6}{t_s:>11.2f}{t_rs:>11.2f}{t_s / t_rs:>10.1f}x")


if __name__ == "__main__":
    main()

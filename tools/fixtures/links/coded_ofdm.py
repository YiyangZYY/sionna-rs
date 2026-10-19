"""Reference BLER/BER curve for `links/coded_ofdm` over 3GPP TDL-A, from Sionna 2.2.1.

Writes `fixtures/links/coded_ofdm/tdl_bler.npz` for a SISO 5G LDPC + 16-QAM
OFDM link (14 symbols, FFT=64, guards=(5, 6), dc_null=True, cp=6, TDL-A 300ns,
perfect CSI, ZF equalization, APP demapping, 20 BP iterations).

    python tools/fixtures/links/coded_ofdm.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.channel import OFDMChannel
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna.phy.mapping import Constellation, Demapper, Mapper
from sionna.phy.mimo import StreamManagement
from sionna.phy.ofdm import (
    RemoveNulledSubcarriers,
    ResourceGrid,
    ResourceGridDemapper,
    ResourceGridMapper,
)
from sionna.phy.utils import ebnodb2no

OUT = Path(__file__).parents[3] / "fixtures" / "links" / "coded_ofdm"
VERSION = {"sionna_version": np.str_(sionna.__version__)}


def main():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    num_ofdm, fft_size, df, cp = 14, 64, 30e3, 6
    gc = (5, 6)
    num_bits = 4
    num_iter = 20
    batch_size = 512
    num_batches = 8
    num_blocks = batch_size * num_batches
    ebno_db = np.array([4.0, 6.0, 8.0, 10.0], dtype=np.float64)

    rg = ResourceGrid(
        num_ofdm_symbols=num_ofdm, fft_size=fft_size, subcarrier_spacing=df,
        num_tx=1, num_streams_per_tx=1, cyclic_prefix_length=cp,
        num_guard_carriers=gc, dc_null=True, device=dev,
    )
    n = rg.num_data_symbols * num_bits
    k = n // 2
    sm = StreamManagement(np.ones((1, 1)), 1)
    enc = LDPC5GEncoder(k, n, device=dev)
    dec = LDPC5GDecoder(enc, cn_update="boxplus-phi", num_iter=num_iter, device=dev)
    const = Constellation("qam", num_bits, device=dev)
    mapper = Mapper(constellation=const, device=dev)
    rg_mapper = ResourceGridMapper(rg, device=dev)
    rg_demapper = ResourceGridDemapper(rg, sm, device=dev)
    rem_null = RemoveNulledSubcarriers(rg, device=dev)
    demapper = Demapper("app", constellation=const, device=dev)
    tdl = TDL(model="A", delay_spread=300e-9, carrier_frequency=3.5e9,
              min_speed=3.0, max_speed=3.0, device=dev)
    ch = OFDMChannel(tdl, rg, return_channel=True, device=dev)

    torch.manual_seed(2027)
    ber = np.zeros(len(ebno_db), dtype=np.float64)
    bler = np.zeros(len(ebno_db), dtype=np.float64)

    with torch.no_grad():
        for i, snr in enumerate(ebno_db):
            no = ebnodb2no(float(snr), num_bits, k / n, resource_grid=rg)
            bit_errs, blk_errs = 0, 0
            for _ in range(num_batches):
                b = torch.randint(0, 2, (batch_size, k), dtype=torch.float32, device=dev)
                c = enc(b)
                x = mapper(c).reshape(batch_size, 1, 1, rg.num_data_symbols)
                x_rg = rg_mapper(x)
                y, h = ch(x_rg, no)
                # SISO perfect-CSI ZF equalization on data REs.
                y_eff = rem_null(y)
                h_eff = rem_null(h[:, :, :, 0, 0, :, :])
                x_hat = y_eff / h_eff
                no_eff = no / h_eff.abs().square().clamp_min(1e-12)
                llr = demapper(x_hat.reshape(batch_size, -1), no_eff.reshape(batch_size, -1))
                b_hat = dec(llr)
                diff = b != b_hat
                bit_errs += int(diff.sum().item())
                blk_errs += int(diff.any(dim=-1).sum().item())
            ber[i] = bit_errs / (num_blocks * k)
            bler[i] = blk_errs / num_blocks
            print(f"ebno={snr:.1f} dB  ber={ber[i]:.5f}  bler={bler[i]:.5f}")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "tdl_bler.npz"
    np.savez_compressed(
        path,
        **VERSION,
        k=np.int64(k),
        n=np.int64(n),
        num_ofdm_symbols=np.int64(num_ofdm),
        fft_size=np.int64(fft_size),
        subcarrier_spacing=np.float64(df),
        cp_length=np.int64(cp),
        num_guard_carriers=np.array(gc, dtype=np.int64),
        num_bits_per_symbol=np.int64(num_bits),
        num_iter=np.int64(num_iter),
        num_blocks=np.int64(num_blocks),
        ebno_db=ebno_db,
        ber=ber,
        bler=bler,
    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

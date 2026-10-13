"""Reference BLER/BER curve for `links/coded_qam`, from Sionna 2.2.1.

Writes `fixtures/links/coded_qam/bler.npz` containing Sionna's simulated BLER
and BER statistics (not raw draws) for a 5G LDPC (k=200, n=400) + 16-QAM link
over AWGN at four waterfall Eb/N0 points.

    python tools/fixtures/links/coded_qam.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.channel import AWGN
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna.phy.mapping import Constellation, Demapper, Mapper
from sionna.phy.utils import ebnodb2no

OUT = Path(__file__).parents[3] / "fixtures" / "links" / "coded_qam"
VERSION = {"sionna_version": np.str_(sionna.__version__)}


def main():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    k, n, num_bits = 200, 400, 4
    num_iter = 20
    batch_size = 1000
    num_batches = 8
    num_blocks = batch_size * num_batches
    ebno_db = np.array([2.5, 3.0, 3.5, 4.0], dtype=np.float64)

    enc = LDPC5GEncoder(k, n, device=dev)
    dec = LDPC5GDecoder(enc, cn_update="boxplus-phi", num_iter=num_iter, device=dev)
    const = Constellation("qam", num_bits, device=dev)
    mapper = Mapper(constellation=const, device=dev)
    demapper = Demapper("app", constellation=const, device=dev)
    awgn = AWGN(device=dev)

    torch.manual_seed(2026)
    ber = np.zeros(len(ebno_db), dtype=np.float64)
    bler = np.zeros(len(ebno_db), dtype=np.float64)

    with torch.no_grad():
        for i, snr in enumerate(ebno_db):
            no = ebnodb2no(float(snr), num_bits, k / n)
            bit_errs = 0
            blk_errs = 0
            for _ in range(num_batches):
                b = torch.randint(0, 2, (batch_size, k), dtype=torch.float32, device=dev)
                c = enc(b)
                x = mapper(c)
                y = awgn(x, no)
                llr = demapper(y, no)
                b_hat = dec(llr)
                diff = b != b_hat
                bit_errs += int(diff.sum().item())
                blk_errs += int(diff.any(dim=-1).sum().item())
            ber[i] = bit_errs / (num_blocks * k)
            bler[i] = blk_errs / num_blocks
            print(f"ebno={snr:.1f} dB  ber={ber[i]:.5f}  bler={bler[i]:.5f}")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "bler.npz"
    np.savez_compressed(
        path,
        **VERSION,
        k=np.int64(k),
        n=np.int64(n),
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

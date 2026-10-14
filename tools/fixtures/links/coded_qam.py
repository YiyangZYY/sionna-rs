"""Reference BLER/BER curves for `links/coded_qam`, from Sionna 2.2.1.

Writes to `fixtures/links/coded_qam/` Sionna's simulated BLER and BER
statistics (not raw draws) for a 5G LDPC (k=200, n=400) + 16-QAM link at four
or five Eb/N0 points on the waterfall:
- `bler.npz`: over AWGN;
- `bler_rayleigh.npz`: over i.i.d. Rayleigh fading per symbol
  (`FlatFadingChannel` with one antenna), the receiver knowing the channel:
  it equalises (`y / h`, noise `no / |h|^2`) and demaps, Sionna's usual chain.

    python tools/fixtures/links/coded_qam.py [awgn|rayleigh]   # default: both
"""

import sys
from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.channel import AWGN, FlatFadingChannel
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna.phy.mapping import Constellation, Demapper, Mapper
from sionna.phy.utils import ebnodb2no

OUT = Path(__file__).parents[3] / "fixtures" / "links" / "coded_qam"
VERSION = {"sionna_version": np.str_(sionna.__version__)}

CURVES = {
    # channel: (file, Eb/N0 points in dB)
    "awgn": ("bler.npz", [2.5, 3.0, 3.5, 4.0]),
    "rayleigh": ("bler_rayleigh.npz", [4.5, 5.0, 5.5, 6.0, 6.5]),
}


def simulate(channel, ebno_db):
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    k, n, num_bits = 200, 400, 4
    num_iter = 20
    batch_size = 1000
    num_batches = 8
    num_blocks = batch_size * num_batches

    enc = LDPC5GEncoder(k, n, device=dev)
    dec = LDPC5GDecoder(enc, cn_update="boxplus-phi", num_iter=num_iter, device=dev)
    const = Constellation("qam", num_bits, device=dev)
    mapper = Mapper(constellation=const, device=dev)
    demapper = Demapper("app", constellation=const, device=dev)
    awgn = AWGN(device=dev)
    fading = FlatFadingChannel(1, 1, return_channel=True, device=dev)

    def receive(x, no):
        if channel == "awgn":
            return demapper(awgn(x, no), no)
        shape = x.shape
        y, h = fading(x.reshape(-1, 1), no)  # one gain per symbol
        y, h = y.reshape(shape), h.reshape(shape)
        return demapper(y / h, no / h.abs() ** 2)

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
                b_hat = dec(receive(mapper(enc(b)), no))
                diff = b != b_hat
                bit_errs += int(diff.sum().item())
                blk_errs += int(diff.any(dim=-1).sum().item())
            ber[i] = bit_errs / (num_blocks * k)
            bler[i] = blk_errs / num_blocks
            print(f"{channel}: ebno={snr:.1f} dB  ber={ber[i]:.5f}  bler={bler[i]:.5f}")

    return dict(k=np.int64(k), n=np.int64(n), num_bits_per_symbol=np.int64(num_bits),
                num_iter=np.int64(num_iter), num_blocks=np.int64(num_blocks),
                ebno_db=np.array(ebno_db, dtype=np.float64), ber=ber, bler=bler)


def main(channels):
    OUT.mkdir(parents=True, exist_ok=True)
    for channel in channels:
        name, ebno_db = CURVES[channel]
        np.savez_compressed(OUT / name, **VERSION, channel=np.str_(channel),
                            **simulate(channel, ebno_db))
        print(f"wrote {OUT / name}")


if __name__ == "__main__":
    main(sys.argv[1:] or list(CURVES))

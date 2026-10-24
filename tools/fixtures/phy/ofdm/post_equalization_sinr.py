"""Test vectors for `LMMSEPostEqualizationSINR`, from Sionna 2.2.1.

Writes `fixtures/phy/ofdm/post_equalization_sinr.npz` in double precision on CPU.
Two receivers, each detecting the two streams of its own transmitter, so the
other transmitter's streams interfere. Covers a full-shape and a scalar noise
variance, a mismatched channel estimate, and no interference whitening.

    python tools/fixtures/phy/ofdm/post_equalization_sinr.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.mimo import StreamManagement
from sionna.phy.ofdm import LMMSEPostEqualizationSINR, ResourceGrid

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "ofdm"
VERSION = {"sionna_version": np.str_(sionna.__version__)}


def crandn(shape, gen):
    r = torch.randn(shape, generator=gen, dtype=torch.float64)
    i = torch.randn(shape, generator=gen, dtype=torch.float64)
    return torch.complex(r, i) / np.sqrt(2.0)


def main():
    gen = torch.Generator().manual_seed(411)
    batch, num_rx, num_rx_ant, num_tx, num_streams, num_ofdm, fft_size = 2, 2, 4, 2, 2, 3, 8
    rg = ResourceGrid(num_ofdm_symbols=num_ofdm, fft_size=fft_size, subcarrier_spacing=30e3,
                      num_tx=num_tx, num_streams_per_tx=num_streams,
                      precision="double", device="cpu")
    sm = StreamManagement(np.eye(num_rx, num_tx, dtype=np.int32), num_streams)
    sinr = LMMSEPostEqualizationSINR(rg, sm, precision="double", device="cpu")

    shape = (batch, num_rx, num_rx_ant, num_tx, num_streams, num_ofdm, fft_size)
    h = crandn(shape, gen)
    h_hat = h + 0.3 * crandn(shape, gen)
    no = torch.rand((batch, num_rx, num_rx_ant, num_ofdm, fft_size), generator=gen,
                    dtype=torch.float64) * 0.5 + 0.05

    arrays = {"h": h.numpy(), "h_hat": h_hat.numpy(), "no": no.numpy()}
    arrays["sinr"] = sinr(h, no).numpy()
    arrays["sinr_scalar_no"] = sinr(h, torch.tensor(0.2, dtype=torch.float64)).numpy()
    arrays["sinr_hat"] = sinr(h, no, h_eff_hat=h_hat).numpy()
    arrays["sinr_no_whitening"] = sinr(h, no, interference_whitening=False).numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "post_equalization_sinr.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays")


if __name__ == "__main__":
    main()

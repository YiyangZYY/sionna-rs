"""Test vectors for `phy/ofdm/detection` wrappers, from Sionna 2.2.1.

Writes `fixtures/phy/ofdm/detection.npz` in double precision on CPU on a
2-RX × 2-TX (2 streams/TX, 4 RX ant) OFDM ResourceGrid with guards, DC null,
Kronecker pilots, inter-cell interference, nonzero `err_var`, and non-scalar `no`.

    python tools/fixtures/phy/ofdm/detection.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.mimo import StreamManagement
from sionna.phy.ofdm import (
    EPDetector,
    KBestDetector,
    LinearDetector,
    MMSEPICDetector,
    MaximumLikelihoodDetector,
    MaximumLikelihoodDetectorWithPrior,
    ResourceGrid,
)

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "ofdm"
VERSION = {"sionna_version": np.str_(sionna.__version__)}


def crandn(shape, gen):
    r = torch.randn(shape, generator=gen, dtype=torch.float64)
    i = torch.randn(shape, generator=gen, dtype=torch.float64)
    return torch.complex(r, i) / np.sqrt(2.0)


def main():
    gen = torch.Generator().manual_seed(306)
    arrays = {}

    batch = 2
    num_rx, num_rx_ant = 2, 4
    num_tx, num_streams = 2, 2
    num_ofdm, fft_size = 6, 16
    gc = (1, 2)  # eff_sc = 16 - 1 - 3 = 12 (divisible by 2*2=4)
    num_bits = 2  # QPSK so ML is fast and compact

    rg = ResourceGrid(
        num_ofdm_symbols=num_ofdm,
        fft_size=fft_size,
        subcarrier_spacing=30e3,
        num_tx=num_tx,
        num_streams_per_tx=num_streams,
        cyclic_prefix_length=4,
        num_guard_carriers=gc,
        dc_null=True,
        pilot_pattern="kronecker",
        pilot_ofdm_symbol_indices=[1, 4],
        precision="double",
        device="cpu",
    )
    assoc = np.array([[1, 0], [0, 1]], dtype=np.int32)
    sm = StreamManagement(assoc, num_streams_per_tx=num_streams)

    y = crandn((batch, num_rx, num_rx_ant, num_ofdm, fft_size), gen)
    h_hat = crandn(
        (batch, num_rx, num_rx_ant, num_tx, num_streams, num_ofdm, rg.num_effective_subcarriers),
        gen,
    )
    err_var = torch.rand(
        (batch, num_rx, 1, num_tx, num_streams, num_ofdm, rg.num_effective_subcarriers),
        generator=gen,
        dtype=torch.float64,
    ) * 0.05
    no_vec = torch.tensor([0.1, 0.2], dtype=torch.float64)
    prior_bit = torch.randn(
        (batch, num_tx, num_streams, rg.num_data_symbols * num_bits),
        generator=gen,
        dtype=torch.float64,
    )

    arrays["assoc"] = assoc
    arrays["pilot_mask"] = rg.pilot_pattern.mask.numpy()
    arrays["pilots"] = rg.pilot_pattern.pilots.numpy()
    arrays["y"] = y.numpy()
    arrays["h_hat"] = h_hat.numpy()
    arrays["err_var"] = err_var.numpy()
    arrays["no_vec"] = no_vec.numpy()
    arrays["prior_bit"] = prior_bit.numpy()

    lin = LinearDetector("lmmse", "bit", "app", rg, sm, "qam", num_bits, precision="double", device="cpu")
    arrays["ofdm_lin"] = lin(y, h_hat, err_var, no_vec).numpy()

    ml = MaximumLikelihoodDetector("bit", "maxlog", rg, sm, "qam", num_bits, precision="double", device="cpu")
    arrays["ofdm_ml"] = ml(y, h_hat, err_var, no_vec).numpy()

    # For OFDMDetectorWithPrior, Sionna requires num_tx * num_streams_per_tx == num_streams_per_rx
    # (1-cell multi-stream or all TX detected by each RX), so test it on a 1-RX x 1-TX (2-stream) grid.
    rg1 = ResourceGrid(
        num_ofdm_symbols=num_ofdm,
        fft_size=fft_size,
        subcarrier_spacing=30e3,
        num_tx=1,
        num_streams_per_tx=2,
        cyclic_prefix_length=4,
        num_guard_carriers=gc,
        dc_null=True,
        pilot_pattern="kronecker",
        pilot_ofdm_symbol_indices=[1, 4],
        precision="double",
        device="cpu",
    )
    sm1 = StreamManagement(np.ones((1, 1), dtype=np.int32), num_streams_per_tx=2)
    y1 = y[:, :1]
    h1 = h_hat[:, :1, :, :1]
    ev1 = err_var[:, :1, :, :1]
    pr1 = torch.randn(
        (batch, 1, 2, rg1.num_data_symbols * num_bits),
        generator=gen,
        dtype=torch.float64,
    )
    arrays["pilot_mask_1"] = rg1.pilot_pattern.mask.numpy()
    arrays["pilots_1"] = rg1.pilot_pattern.pilots.numpy()
    arrays["prior_bit_1"] = pr1.numpy()

    mlp = MaximumLikelihoodDetectorWithPrior("bit", "app", rg1, sm1, "qam", num_bits, precision="double", device="cpu")
    arrays["ofdm_mlp"] = mlp(y1, h1, pr1, ev1, no_vec).numpy()

    kb = KBestDetector("bit", num_streams, k=8, resource_grid=rg, stream_management=sm,
                       constellation_type="qam", num_bits_per_symbol=num_bits,
                       use_real_rep=True, precision="double", device="cpu")
    arrays["ofdm_kbest"] = kb(y, h_hat, err_var, no_vec).numpy()

    ep = EPDetector("bit", rg, sm, num_bits_per_symbol=num_bits, l=6, beta=0.9, precision="double", device="cpu")
    arrays["ofdm_ep"] = ep(y, h_hat, err_var, no_vec).numpy()

    pic = MMSEPICDetector("bit", "maxlog", rg1, sm1, num_iter=2, constellation_type="qam",
                          num_bits_per_symbol=num_bits, precision="double", device="cpu")
    arrays["ofdm_pic"] = pic(y1, h1, pr1, ev1, no_vec).numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "detection.npz"
    np.savez_compressed(out_path, **VERSION, **arrays)
    print(f"wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(arrays)} arrays)")


if __name__ == "__main__":
    main()

"""Test vectors for `phy/channel` OFDM and time-domain helpers, from Sionna 2.2.1.

Writes `fixtures/phy/channel/ofdm_time.npz` in double precision on CPU:
- `subcarrier_frequencies` (even and odd) and `time_frequency_vector`;
- `cir_to_ofdm_channel` (4D and 6D `tau`, normalized and unnormalized);
- `cir_to_time_channel` (4D and 6D `tau`, normalized and unnormalized);
- `ApplyOFDMChannel` and `ApplyTimeChannel` (noiseless MIMO).

    python tools/fixtures/phy/channel/ofdm_time.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.channel import (
    ApplyOFDMChannel,
    ApplyTimeChannel,
    cir_to_ofdm_channel,
    cir_to_time_channel,
    subcarrier_frequencies,
    time_frequency_vector,
)

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "channel"
VERSION = {"sionna_version": np.str_(sionna.__version__)}


def crandn(shape, gen):
    r = torch.randn(shape, generator=gen, dtype=torch.float64)
    i = torch.randn(shape, generator=gen, dtype=torch.float64)
    return torch.complex(r, i)


def main():
    gen = torch.Generator().manual_seed(202)
    arrays = {}

    arrays["freqs_even"] = subcarrier_frequencies(16, 30e3, precision="double", device="cpu").numpy()
    arrays["freqs_odd"] = subcarrier_frequencies(15, 30e3, precision="double", device="cpu").numpy()
    t_e, f_e = time_frequency_vector(16, 1e-6, precision="double", device="cpu")
    t_o, f_o = time_frequency_vector(15, 1e-6, precision="double", device="cpu")
    arrays["tf_t_even"], arrays["tf_f_even"] = t_e.numpy(), f_e.numpy()
    arrays["tf_t_odd"], arrays["tf_f_odd"] = t_o.numpy(), f_o.numpy()

    # CIR -> OFDM & time channels (4D tau and 6D tau)
    # a: [B=2, num_rx=2, num_rx_ant=2, num_tx=2, num_tx_ant=3, num_paths=5, num_t=7]
    a = crandn((2, 2, 2, 2, 3, 5, 7), gen)
    tau_4d = torch.rand((2, 2, 2, 5), generator=gen, dtype=torch.float64) * 5e-7
    tau_6d = torch.rand((2, 2, 2, 2, 3, 5), generator=gen, dtype=torch.float64) * 5e-7
    freqs = subcarrier_frequencies(16, 30e3, precision="double", device="cpu")

    arrays["a"] = a.numpy()
    arrays["tau_4d"] = tau_4d.numpy()
    arrays["tau_6d"] = tau_6d.numpy()
    arrays["h_ofdm_4d"] = cir_to_ofdm_channel(freqs, a, tau_4d, normalize=False).numpy()
    arrays["h_ofdm_4d_norm"] = cir_to_ofdm_channel(freqs, a, tau_4d, normalize=True).numpy()
    arrays["h_ofdm_6d"] = cir_to_ofdm_channel(freqs, a, tau_6d, normalize=False).numpy()

    bw = 1e6
    l_min, l_max = -4, 6
    arrays["h_time_4d"] = cir_to_time_channel(bw, a, tau_4d, l_min, l_max, normalize=False).numpy()
    arrays["h_time_4d_norm"] = cir_to_time_channel(bw, a, tau_4d, l_min, l_max, normalize=True).numpy()
    arrays["h_time_6d"] = cir_to_time_channel(bw, a, tau_6d, l_min, l_max, normalize=False).numpy()

    # ApplyOFDMChannel (noiseless MIMO)
    x_ofdm = crandn((2, 2, 3, 7, 16), gen)
    h_ofdm = torch.from_numpy(arrays["h_ofdm_4d"])
    apply_ofdm = ApplyOFDMChannel(precision="double", device="cpu")
    arrays["x_ofdm"] = x_ofdm.numpy()
    arrays["y_ofdm"] = apply_ofdm(x_ofdm, h_ofdm).numpy()

    # ApplyTimeChannel (noiseless MIMO)
    num_t = 12
    l_tot = l_max - l_min + 1
    x_time = crandn((2, 2, 3, num_t), gen)
    h_time = crandn((2, 2, 2, 2, 3, num_t + l_tot - 1, l_tot), gen)
    apply_time = ApplyTimeChannel(num_t, l_tot, precision="double", device="cpu")
    arrays["x_time"] = x_time.numpy()
    arrays["h_time_apply"] = h_time.numpy()
    arrays["y_time"] = apply_time(x_time, h_time).numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "ofdm_time.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays")


if __name__ == "__main__":
    main()

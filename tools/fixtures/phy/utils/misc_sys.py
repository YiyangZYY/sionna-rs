"""Test vectors for the system-level parts of `phy/utils/misc` and
`phy/nr/utils`.

Writes `fixtures/phy/utils/misc_sys.npz` on CPU: `SplineGriddataInterpolation`
(`struct` on a BLER-like grid with zeros, at degrees 1 and 3, and `unstruct`
from scattered points, linear and nearest), `MCSDecoderNR` and
`TransportBlockNR` over tables, categories and sizes, and the number of
coded bits of `CodedAWGNChannelNR` for a few settings.

    python tools/fixtures/phy/utils/misc_sys.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.nr.utils import CodedAWGNChannelNR, MCSDecoderNR, TransportBlockNR
from sionna.phy.utils import SplineGriddataInterpolation

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "utils"
VERSION = {"sionna_version": np.str_(sionna.__version__)}


def main():
    sionna.phy.config.device = "cpu"
    rng = np.random.default_rng(3)
    arrays = {}
    interp = SplineGriddataInterpolation()

    # BLER over (code block size, SNR): falling with SNR, exactly 0 at the top.
    cbs = np.array([24.0, 100.0, 400.0, 1000.0, 3000.0])
    snr = np.linspace(-5.0, 10.0, 8)
    bler = 1 / (1 + np.exp(1.5 * (snr[None, :] - 2.0 + np.log10(cbs)[:, None])))
    bler[:, -1] = 0.0
    cbs_i, snr_i = np.linspace(20.0, 3500.0, 7), np.linspace(-6.0, 11.0, 13)
    arrays.update(cbs=cbs, snr=snr, bler=bler, cbs_i=cbs_i, snr_i=snr_i)
    for degree in (1, 3):
        arrays[f"struct_{degree}"] = interp.struct(bler, cbs, snr, cbs_i, snr_i,
                                                   spline_degree=degree)
    arrays["struct_nozero"] = interp.struct(bler[:, :-1], cbs, snr[:-1], cbs_i, snr_i)
    # Scattered samples: SNR as a function of (CBS, BLER).
    x = rng.uniform(20.0, 3000.0, 40)
    y = rng.uniform(0.0, 1.0, 40)
    z = 3.0 - np.log10(x) + 4.0 * y
    x_i, y_i = np.linspace(100.0, 2500.0, 6), np.linspace(0.1, 0.9, 5)
    arrays.update(us_x=x, us_y=y, us_z=z, us_x_i=x_i, us_y_i=y_i)
    for method in ("linear", "nearest"):
        arrays[f"unstruct_{method}"] = interp.unstruct(z, x, y, x_i, y_i, griddata_method=method)

    mcs = torch.arange(0, 28)
    for table in (1, 2, 3):
        for category in (0, 1):
            m, r = MCSDecoderNR()(mcs, table, category, check_index_validity=False)
            arrays[f"mcs_t{table}_c{category}_m"] = m.numpy()
            arrays[f"mcs_t{table}_c{category}_r"] = r.numpy()
    m, r = MCSDecoderNR()(torch.tensor([3, 9, 15]), torch.tensor([1, 2, 3]),
                          torch.tensor([0, 1, 0]), check_index_validity=False,
                          transform_precoding=True, pi2bpsk=True)
    arrays["mcs_mixed_m"], arrays["mcs_mixed_r"] = m.numpy(), r.numpy()

    mod = torch.tensor([2, 4, 6, 8, 2, 6])
    rate = torch.tensor([0.12, 0.33, 0.5, 0.75, 0.9, 0.6])
    coded = torch.tensor([200, 1000, 5000, 20000, 100000, 40000])
    tb, cb, num_cb = TransportBlockNR().transport_block_size(mod, rate, coded)
    arrays.update(tb_mod=mod.numpy(), tb_rate=rate.numpy(), tb_coded=coded.numpy(),
                  tb_size=tb.numpy(), tb_cb_size=cb.numpy(), tb_num_cb=num_cb.numpy())

    settings = np.array([[2, 100, 0.3], [4, 500, 0.5], [6, 1000, 0.77], [8, 333, 0.9]])
    arrays["channel_settings"] = settings
    arrays["channel_num_coded_bits"] = np.array(
        [CodedAWGNChannelNR(int(m), int(k), r).num_coded_bits for m, k, r in settings])

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "misc_sys.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()

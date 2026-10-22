"""Test vectors for `phy/mimo/utils` and `phy/mimo/equalization`, from Sionna 2.2.1.

Writes `fixtures/phy/mimo/equalization.npz` in double precision on CPU:
- `complex2real_*` and `real2complex_*` (vector, matrix, covariance, channel);
- `whiten_channel` (with correlated Hermitian PD interference+noise covariance `s`);
- `lmmse_matrix` (`s=None` and general `s`);
- `lmmse_equalizer` (`whiten_interference=True` and `False`),
  `zf_equalizer`, and `mf_equalizer`.

    python tools/fixtures/phy/mimo/equalization.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.mimo import (
    complex2real_channel,
    complex2real_covariance,
    complex2real_matrix,
    complex2real_vector,
    lmmse_equalizer,
    lmmse_matrix,
    mf_equalizer,
    real2complex_channel,
    real2complex_covariance,
    real2complex_matrix,
    real2complex_vector,
    whiten_channel,
    zf_equalizer,
)

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "mimo"
VERSION = {"sionna_version": np.str_(sionna.__version__)}


def crandn(shape, gen):
    r = torch.randn(shape, generator=gen, dtype=torch.float64)
    i = torch.randn(shape, generator=gen, dtype=torch.float64)
    return torch.complex(r, i) / np.sqrt(2.0)


def make_hpd(batch_shape, n, gen):
    a = crandn((*batch_shape, n, n), gen)
    eye = torch.eye(n, dtype=torch.complex128)
    return a @ a.mH + 0.5 * eye


def main():
    gen = torch.Generator().manual_seed(301)
    arrays = {}

    batch = (2, 3)
    m, k = 4, 3  # 4 RX antennas, 3 TX streams

    y = crandn((*batch, m), gen)
    h = crandn((*batch, m, k), gen)
    s = make_hpd(batch, m, gen)

    arrays["y"] = y.numpy()
    arrays["h"] = h.numpy()
    arrays["s"] = s.numpy()

    # 1. complex2real / real2complex helpers
    yr = complex2real_vector(y)
    hr = complex2real_matrix(h)
    sr = complex2real_covariance(s)
    yc, hc, sc = complex2real_channel(y, h, s)

    arrays["yr"] = yr.numpy()
    arrays["hr"] = hr.numpy()
    arrays["sr"] = sr.numpy()
    arrays["y_rt"] = real2complex_vector(yr).numpy()
    arrays["h_rt"] = real2complex_matrix(hr).numpy()
    arrays["s_rt"] = real2complex_covariance(sr).numpy()
    arrays["yc_ch"] = yc.numpy()
    arrays["hc_ch"] = hc.numpy()
    arrays["sc_ch"] = sc.numpy()
    yr_rt, hr_rt, sr_rt = real2complex_channel(yc, hc, sc)
    arrays["yc_ch_rt"] = yr_rt.numpy()
    arrays["hc_ch_rt"] = hr_rt.numpy()
    arrays["sc_ch_rt"] = sr_rt.numpy()

    # 2. whiten_channel
    yw, hw, sw = whiten_channel(y, h, s, return_s=True)
    arrays["yw"] = yw.numpy()
    arrays["hw"] = hw.numpy()
    arrays["sw"] = sw.numpy()

    # 3. lmmse_matrix
    arrays["g_lmmse_s"] = lmmse_matrix(h, s, precision="double").resolve_conj().numpy()
    arrays["g_lmmse_none"] = lmmse_matrix(h, None, precision="double").resolve_conj().numpy()

    # 4. Equalizers
    xh, no = lmmse_equalizer(y, h, s, whiten_interference=True, precision="double")
    arrays["lmmse_w_x"] = xh.numpy()
    arrays["lmmse_w_no"] = no.numpy()

    xh, no = lmmse_equalizer(y, h, s, whiten_interference=False, precision="double")
    arrays["lmmse_nw_x"] = xh.numpy()
    arrays["lmmse_nw_no"] = no.numpy()

    xh, no = zf_equalizer(y, h, s, precision="double")
    arrays["zf_x"] = xh.numpy()
    arrays["zf_no"] = no.numpy()

    xh, no = mf_equalizer(y, h, s, precision="double")
    arrays["mf_x"] = xh.numpy()
    arrays["mf_no"] = no.numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "equalization.npz"
    np.savez_compressed(out_path, **VERSION, **arrays)
    size_kb = out_path.stat().st_size / 1024
    print(f"wrote {out_path} ({size_kb:.1f} KB, {len(arrays)} arrays)")


if __name__ == "__main__":
    main()

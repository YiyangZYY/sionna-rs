"""Test vectors for `phy/mimo/detection` (Linear, ML, K-Best, EP, MMSE-PIC),
from Sionna 2.2.1.

Writes `fixtures/phy/mimo/detection.npz` in double precision on CPU.

    python tools/fixtures/phy/mimo/detection.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.mimo import (
    EPDetector,
    KBestDetector,
    LinearDetector,
    MMSEPICDetector,
    MaximumLikelihoodDetector,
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
    return (a @ a.mH + 0.5 * eye) * 0.2


def main():
    gen = torch.Generator().manual_seed(305)
    arrays = {}

    batch = (2, 3)
    m, s = 4, 2  # 4 RX ant, 2 TX streams
    num_bits = 4  # 16-QAM
    num_points = 1 << num_bits

    y = crandn((*batch, m), gen)
    h = crandn((*batch, m, s), gen)
    cov = make_hpd(batch, m, gen)
    prior_bit = torch.randn((*batch, s, num_bits), generator=gen, dtype=torch.float64) * 1.5
    prior_sym = torch.randn((*batch, s, num_points), generator=gen, dtype=torch.float64)

    arrays["y"] = y.numpy()
    arrays["h"] = h.numpy()
    arrays["s"] = cov.numpy()
    arrays["prior_bit"] = prior_bit.numpy()
    arrays["prior_sym"] = prior_sym.numpy()

    # 1. LinearDetector
    for eq in ("lmmse", "zf", "mf"):
        det = LinearDetector(eq, "bit", "app", "qam", num_bits, precision="double", device="cpu")
        arrays[f"lin_{eq}_bit_app"] = det(y, h, cov).numpy()
    det = LinearDetector("lmmse", "symbol", "app", "qam", num_bits, precision="double", device="cpu")
    arrays["lin_lmmse_sym"] = det(y, h, cov).numpy()
    det = LinearDetector("lmmse", "symbol", "app", "qam", num_bits, hard_out=True, precision="double", device="cpu")
    arrays["lin_lmmse_sym_hard"] = det(y, h, cov).numpy()

    # 2. MaximumLikelihoodDetector
    for meth in ("app", "maxlog"):
        det = MaximumLikelihoodDetector("bit", meth, s, "qam", num_bits, precision="double", device="cpu")
        arrays[f"ml_bit_{meth}"] = det(y, h, cov).numpy()
        arrays[f"ml_bit_{meth}_prior"] = det(y, h, cov, prior_bit).numpy()
    det = MaximumLikelihoodDetector("symbol", "app", s, "qam", num_bits, precision="double", device="cpu")
    arrays["ml_sym_app"] = det(y, h, cov).numpy()
    arrays["ml_sym_app_prior"] = det(y, h, cov, prior_sym).numpy()
    det = MaximumLikelihoodDetector("symbol", "maxlog", s, "qam", num_bits, hard_out=True, precision="double", device="cpu")
    arrays["ml_sym_hard"] = det(y, h, cov).numpy()

    # 3. KBestDetector (complex and real-valued representations)
    for use_real, tag in [(False, "cplx"), (True, "real")]:
        det = KBestDetector("bit", s, k=16, constellation_type="qam", num_bits_per_symbol=num_bits,
                            use_real_rep=use_real, precision="double", device="cpu")
        arrays[f"kbest_{tag}_bit"] = det(y, h, cov).numpy()
        det_h = KBestDetector("bit", s, k=16, constellation_type="qam", num_bits_per_symbol=num_bits,
                              hard_out=True, use_real_rep=use_real, precision="double", device="cpu")
        arrays[f"kbest_{tag}_bit_hard"] = det_h(y, h, cov).numpy()
        det_s = KBestDetector("symbol", s, k=16, constellation_type="qam", num_bits_per_symbol=num_bits,
                              hard_out=True, use_real_rep=use_real, precision="double", device="cpu")
        arrays[f"kbest_{tag}_sym_hard"] = det_s(y, h, cov).numpy()

    # 4. EPDetector
    det = EPDetector("bit", num_bits, hard_out=False, l=10, beta=0.9, precision="double", device="cpu")
    arrays["ep_bit"] = det(y, h, cov).numpy()
    det = EPDetector("bit", num_bits, hard_out=True, l=10, beta=0.9, precision="double", device="cpu")
    arrays["ep_bit_hard"] = det(y, h, cov).numpy()
    det = EPDetector("symbol", num_bits, hard_out=False, l=10, beta=0.9, precision="double", device="cpu")
    arrays["ep_sym"] = det(y, h, cov).numpy()
    det = EPDetector("symbol", num_bits, hard_out=True, l=10, beta=0.9, precision="double", device="cpu")
    arrays["ep_sym_hard"] = det(y, h, cov).numpy()

    # 5. MMSEPICDetector
    for meth in ("app", "maxlog"):
        det = MMSEPICDetector("bit", meth, num_iter=3, constellation_type="qam",
                              num_bits_per_symbol=num_bits, precision="double", device="cpu")
        arrays[f"pic_bit_{meth}"] = det(y, h, cov, prior_bit).numpy()
    det = MMSEPICDetector("symbol", "maxlog", num_iter=2, constellation_type="qam",
                          num_bits_per_symbol=num_bits, precision="double", device="cpu")
    arrays["pic_sym_maxlog"] = det(y, h, cov, prior_sym).numpy()
    det = MMSEPICDetector("symbol", "maxlog", num_iter=2, constellation_type="qam",
                          num_bits_per_symbol=num_bits, hard_out=True, precision="double", device="cpu")
    arrays["pic_sym_hard"] = det(y, h, cov, prior_sym).numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "detection.npz"
    np.savez_compressed(out_path, **VERSION, **arrays)
    print(f"wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(arrays)} arrays)")


if __name__ == "__main__":
    main()

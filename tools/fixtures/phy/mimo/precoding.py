"""Test vectors for `phy/mimo/precoding`, from Sionna 2.2.1.

Writes `fixtures/phy/mimo/precoding.npz` in double precision on CPU.

    python tools/fixtures/phy/mimo/precoding.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.mimo import (
    cbf_precoding_matrix,
    flatten_precoding_mat,
    grid_of_beams_dft,
    grid_of_beams_dft_ula,
    normalize_precoding_power,
    rzf_precoder,
    rzf_precoding_matrix,
)

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "mimo"
VERSION = {"sionna_version": np.str_(sionna.__version__)}


def crandn(shape, gen):
    r = torch.randn(shape, generator=gen, dtype=torch.float64)
    i = torch.randn(shape, generator=gen, dtype=torch.float64)
    return torch.complex(r, i) / np.sqrt(2.0)


def main():
    gen = torch.Generator().manual_seed(307)
    arrays = {}

    batch = (2, 3)
    k, m = 3, 6
    x = crandn((*batch, k), gen)
    h = crandn((*batch, k, m), gen)
    alpha = torch.tensor([[0.05, 0.2, 0.5], [0.1, 0.3, 0.8]], dtype=torch.float64)

    arrays["x"] = x.numpy()
    arrays["h"] = h.numpy()
    arrays["alpha"] = alpha.numpy()

    arrays["g_zf"] = rzf_precoding_matrix(h, alpha=0.0, precision="double").numpy()
    arrays["g_rzf"] = rzf_precoding_matrix(h, alpha=alpha, precision="double").numpy()
    arrays["g_cbf"] = cbf_precoding_matrix(h, precision="double").numpy()
    xp, gp = rzf_precoder(x, h, alpha=alpha, return_precoding_matrix=True, precision="double")
    arrays["x_rzf"] = xp.numpy()
    arrays["g_rzf_from_precoder"] = gp.numpy()

    arrays["gob_ula"] = grid_of_beams_dft_ula(8, oversmpl=2, precision="double", device="cpu").numpy()
    arrays["gob_2d"] = grid_of_beams_dft(4, 6, oversmpl_v=2, oversmpl_h=3, precision="double", device="cpu").numpy()

    mat = crandn((2, 3, 4), gen)
    arrays["mat"] = mat.numpy()
    arrays["flat_col"] = flatten_precoding_mat(mat, by_column=True).numpy()
    arrays["flat_row"] = flatten_precoding_mat(mat, by_column=False).numpy()

    vec = crandn((4, 6), gen) * 3.0
    arrays["vec"] = vec.numpy()
    arrays["vec_unit"] = normalize_precoding_power(vec, precision="double").numpy()
    arrays["vec_pow"] = normalize_precoding_power(vec, [0.5, 1.0, 2.5, 0.0], precision="double").numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "precoding.npz"
    np.savez_compressed(out_path, **VERSION, **arrays)
    print(f"wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {len(arrays)} arrays)")


if __name__ == "__main__":
    main()

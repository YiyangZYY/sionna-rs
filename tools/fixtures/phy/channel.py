"""Test vectors for `phy/channel`, from Sionna 2.2.1's `sionna/phy/channel/`.

Writes these files to `fixtures/phy/channel/`:
- `flat_fading.npz`: `ApplyFlatFadingChannel` without noise, in single and
  double precision;
- `spatial_correlation.npz`: `KroneckerModel` (exponential correlations from
  `exp_corr_mat`) and `PerColumnModel` (one-ring correlations from
  `one_ring_corr_mat`) applied to a fixed channel.

`GenerateFlatFadingChannel`, `FlatFadingChannel`, `RayleighBlockFading` and
`AWGN` are random and are tested statistically instead.

    python tools/fixtures/phy/channel.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.channel import (ApplyFlatFadingChannel, KroneckerModel, PerColumnModel,
                                exp_corr_mat, one_ring_corr_mat)

OUT = Path(__file__).parents[3] / "fixtures" / "phy" / "channel"
VERSION = {"sionna_version": np.str_(sionna.__version__)}


def save(name, arrays):
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / name, **VERSION, **arrays)
    print(f"wrote {OUT / name}: {len(arrays)} arrays")


def crandn(g, *shape, dtype):
    return torch.randn(*shape, dtype=dtype, generator=g)


def main():
    g = torch.Generator().manual_seed(2026)
    batch, m, k = 6, 8, 3

    # -----------------------------------------------------------------------
    # ApplyFlatFadingChannel, y = H x
    arrays = {}
    for name, dtype, precision in [("single", torch.complex64, "single"),
                                   ("double", torch.complex128, "double")]:
        x = crandn(g, batch, k, dtype=dtype)
        h = crandn(g, batch, m, k, dtype=dtype)
        y = ApplyFlatFadingChannel(precision=precision, device="cpu")(x, h)
        arrays |= {f"{name}_x": x.numpy(), f"{name}_h": h.numpy(), f"{name}_y": y.numpy()}
    save("flat_fading.npz", arrays)

    # -----------------------------------------------------------------------
    # Spatial correlation, double precision
    h = crandn(g, batch, m, k, dtype=torch.complex128)
    r_tx = exp_corr_mat(torch.tensor(0.4 + 0.2j), k, precision="double", device="cpu")
    r_rx = exp_corr_mat(torch.tensor(0.9), m, precision="double", device="cpu")
    kron = KroneckerModel(r_tx, r_rx, precision="double", device="cpu")
    kron_tx = KroneckerModel(r_tx=r_tx, precision="double", device="cpu")
    phi = torch.tensor([-45.0, 0.0, 30.0], dtype=torch.float64)
    r_cols = one_ring_corr_mat(phi, m, precision="double", device="cpu")  # [k, m, m]
    per_col = PerColumnModel(r_cols, precision="double", device="cpu")
    save("spatial_correlation.npz", {
        "h": h.numpy(), "r_tx": r_tx.numpy(), "r_rx": r_rx.numpy(), "r_cols": r_cols.numpy(),
        "kronecker": kron(h).numpy(), "kronecker_tx_only": kron_tx(h).numpy(),
        "per_column": per_col(h).numpy(),
    })


if __name__ == "__main__":
    main()

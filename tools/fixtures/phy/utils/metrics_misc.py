"""Test vectors for `phy/utils` metrics, conversions, linalg and numerics, from Sionna 2.2.1.

Writes `fixtures/phy/utils/metrics_misc.npz` in double precision on CPU.
`sim_ber` and `sample_bernoulli` draw random numbers, so they are tested by
their behaviour instead.

    python tools/fixtures/phy/utils/metrics_misc.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.ofdm import ResourceGrid
from sionna.phy.utils import (
    bisection_method,
    compute_ber,
    compute_bler,
    count_block_errors,
    count_errors,
    db_to_lin,
    dbm_to_watt,
    ebnodb2no,
    hard_decisions,
    lin_to_db,
    watt_to_dbm,
)
from sionna.phy.utils.linalg import inv_cholesky, matrix_pinv

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "utils"
VERSION = {"sionna_version": np.str_(sionna.__version__)}
D = dict(precision="double", device="cpu")


def main():
    gen = torch.Generator().manual_seed(515)
    arrays = {}

    # Metrics: 6 blocks of 8 bits, with a few flipped.
    b = torch.randint(0, 2, (6, 8), generator=gen, dtype=torch.float64)
    b_hat = b.clone()
    b_hat[0, 0] = 1 - b_hat[0, 0]
    b_hat[2, 3] = 1 - b_hat[2, 3]
    b_hat[2, 7] = 1 - b_hat[2, 7]
    arrays["b"], arrays["b_hat"] = b.numpy(), b_hat.numpy()
    arrays["ber"] = compute_ber(b, b_hat).numpy()
    arrays["bler"] = compute_bler(b, b_hat).numpy()
    arrays["n_bit_errors"] = count_errors(b, b_hat).numpy()
    arrays["n_block_errors"] = count_block_errors(b, b_hat).numpy()

    # Conversions.
    x = torch.tensor([1e-3, 0.5, 1.0, 2.0, 1e3], dtype=torch.float64)
    arrays["x"] = x.numpy()
    arrays["lin_to_db"] = lin_to_db(x, **D).numpy()
    arrays["db_to_lin"] = db_to_lin(x, **D).numpy()
    arrays["watt_to_dbm"] = watt_to_dbm(x, **D).numpy()
    arrays["dbm_to_watt"] = dbm_to_watt(x, **D).numpy()
    llr = torch.tensor([-3.0, -1e-9, 0.0, 1e-9, 4.0], dtype=torch.float64)
    arrays["llr"], arrays["hard"] = llr.numpy(), hard_decisions(llr).numpy()

    # ebnodb2no, with and without a resource grid.
    ebno = torch.tensor([-2.0, 0.0, 3.5, 10.0], dtype=torch.float64)
    arrays["ebno"] = ebno.numpy()
    arrays["no_plain"] = ebnodb2no(ebno, 4, 0.5, **D).numpy()
    arrays["no_qpsk"] = ebnodb2no(ebno, 2, 1.0, **D).numpy()
    rg = ResourceGrid(num_ofdm_symbols=14, fft_size=64, subcarrier_spacing=30e3,
                      num_tx=1, num_streams_per_tx=2, cyclic_prefix_length=6,
                      num_guard_carriers=(3, 4), dc_null=True,
                      pilot_pattern="kronecker", pilot_ofdm_symbol_indices=(2, 11), **D)
    arrays["no_rg"] = ebnodb2no(ebno, 6, 0.75, resource_grid=rg, **D).numpy()

    # linalg: a Hermitian positive definite matrix and a tall matrix.
    def crandn(shape):
        r = torch.randn(shape, generator=gen, dtype=torch.float64)
        i = torch.randn(shape, generator=gen, dtype=torch.float64)
        return torch.complex(r, i)

    a = crandn((3, 5, 5))
    a = a @ a.mH + 5 * torch.eye(5, dtype=torch.complex128)
    tall = crandn((3, 7, 3))
    arrays["a"], arrays["tall"] = a.numpy(), tall.numpy()
    arrays["inv_cholesky"] = inv_cholesky(a).numpy()
    arrays["matrix_pinv"] = matrix_pinv(tall).numpy()

    # numerics: the root of a decreasing function, by bisection and regula falsi.
    def f(x):
        return 4.0 - torch.exp(x)

    left = torch.tensor([0.0, -3.0, 1.0], dtype=torch.float64)
    right = torch.tensor([5.0, 0.5, 1.2], dtype=torch.float64)
    arrays["root_left"], arrays["root_right"] = left.numpy(), right.numpy()
    x_b, f_b = bisection_method(f, left, right, **D)
    x_r, f_r = bisection_method(f, left, right, regula_falsi=True, **D)
    arrays["root_bisect"], arrays["root_bisect_f"] = x_b.numpy(), f_b.numpy()
    arrays["root_falsi"], arrays["root_falsi_f"] = x_r.numpy(), f_r.numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "metrics_misc.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays")


if __name__ == "__main__":
    main()

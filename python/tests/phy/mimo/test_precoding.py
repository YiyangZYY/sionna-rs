"""Tests for `phy/mimo/precoding` against Sionna 2.2.1."""

import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.mimo import (
    cbf_precoding_matrix,
    flatten_precoding_mat,
    grid_of_beams_dft,
    grid_of_beams_dft_ula,
    normalize_precoding_power,
    rzf_precoder,
    rzf_precoding_matrix,
)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_mimo_precoding_matches_sionna(device):
    f = load("phy/mimo/precoding.npz")
    x = torch.from_numpy(f["x"]).to(device)
    h = torch.from_numpy(f["h"]).to(device)
    alpha = torch.from_numpy(f["alpha"]).to(device)
    mat = torch.from_numpy(f["mat"]).to(device)
    vec = torch.from_numpy(f["vec"]).to(device)

    assert rel(rzf_precoding_matrix(h, alpha=0.0), f["g_zf"]) < 1e-12
    assert rel(rzf_precoding_matrix(h, alpha=alpha), f["g_rzf"]) < 1e-12
    assert rel(cbf_precoding_matrix(h), f["g_cbf"]) < 1e-12

    xp, gp = rzf_precoder(x, h, alpha=alpha, return_precoding_matrix=True)
    assert rel(xp, f["x_rzf"]) < 1e-12
    assert rel(gp, f["g_rzf_from_precoder"]) < 1e-12

    assert rel(grid_of_beams_dft_ula(8, oversmpl=2, dtype=torch.complex128, device=device), f["gob_ula"]) < 1e-12
    assert rel(grid_of_beams_dft(4, 6, oversmpl_v=2, oversmpl_h=3, dtype=torch.complex128, device=device), f["gob_2d"]) < 1e-12

    assert rel(flatten_precoding_mat(mat, by_column=True), f["flat_col"]) < 1e-12
    assert rel(flatten_precoding_mat(mat, by_column=False), f["flat_row"]) < 1e-12

    assert rel(normalize_precoding_power(vec), f["vec_unit"]) < 1e-12
    assert rel(normalize_precoding_power(vec, [0.5, 1.0, 2.5, 0.0]), f["vec_pow"]) < 1e-12

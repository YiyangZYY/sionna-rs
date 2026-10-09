"""Polar code utilities against Sionna 2.2.1's test vectors."""

from pathlib import Path

import numpy as np
import pytest

from sionna_rs.phy.fec.polar.utils import (
    generate_5g_ranking,
    generate_dense_polar,
    generate_polar_transform_mat,
    generate_rm_code,
)

FIXTURE = np.load(Path(__file__).parents[5] / "fixtures" / "phy" / "fec" / "polar" / "utils.npz")


@pytest.mark.parametrize("k,n", [(16, 32), (100, 256), (512, 1024)])
def test_5g_ranking_matches_sionna(k, n):
    f, i = generate_5g_ranking(k, n, sort=True)
    assert np.array_equal(f, FIXTURE[f"rank_{k}_{n}/frozen"])
    assert np.array_equal(i, FIXTURE[f"rank_{k}_{n}/info"])
    fu, iu = generate_5g_ranking(k, n, sort=False)
    assert np.array_equal(fu, FIXTURE[f"rank_{k}_{n}/frozen_unsorted"])
    assert np.array_equal(iu, FIXTURE[f"rank_{k}_{n}/info_unsorted"])


@pytest.mark.parametrize("lift", [1, 3, 5])
def test_polar_transform_mat_matches_sionna(lift):
    assert np.array_equal(generate_polar_transform_mat(lift), FIXTURE[f"transform_{lift}"])


@pytest.mark.parametrize("r,m", [(1, 4), (2, 5)])
def test_rm_code_matches_sionna(r, m):
    f, i, n, k, d_min = generate_rm_code(r, m)
    assert np.array_equal(f, FIXTURE[f"rm_{r}_{m}/frozen"])
    assert np.array_equal(i, FIXTURE[f"rm_{r}_{m}/info"])
    assert (n, k, d_min) == (
        int(FIXTURE[f"rm_{r}_{m}/n"]),
        int(FIXTURE[f"rm_{r}_{m}/k"]),
        int(FIXTURE[f"rm_{r}_{m}/d_min"]),
    )


def test_dense_polar_matches_sionna():
    frozen, _ = generate_5g_ranking(32, 64)
    pcm, gm = generate_dense_polar(frozen, 64)
    assert np.array_equal(pcm, FIXTURE["dense_32_64/pcm"])
    assert np.array_equal(gm, FIXTURE["dense_32_64/gm"])
    assert np.all((pcm @ gm.T) % 2 == 0)

"""Tests for `phy/fec/scrambling`, `phy/fec/interleaving`, and `phy/fec/utils`
against Sionna 2.2.1."""

import numpy as np
import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.fec.interleaving import (
    Deinterleaver,
    RandomInterleaver,
    RowColumnInterleaver,
    Turbo3GPPInterleaver,
)
from sionna_rs.phy.fec.scrambling import (
    Descrambler,
    Scrambler,
    TB5GScrambler,
    generate_prng_seq,
)
from sionna_rs.phy.fec.utils import (
    GaussianPriorSource,
    bin2int,
    int2bin,
    int_mod_2,
    j_fun,
    j_fun_inv,
    llr2mi,
)


def test_38211_gold_sequence_matches_sionna():
    f = load("phy/fec/scrambling_interleaving_utils.npz")
    assert np.array_equal(generate_prng_seq(256, 0), f["prng_0"])
    assert np.array_equal(generate_prng_seq(256, 1234 * 2**15 + 513), f["prng_pusch"])
    assert np.array_equal(generate_prng_seq(256, 2**31 - 1), f["prng_max"])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_scramblers_match_sionna(device):
    f = load("phy/fec/scrambling_interleaving_utils.npz")
    bits = torch.from_numpy(f["bits"]).to(device)
    llrs = torch.from_numpy(f["llrs"]).to(device)
    seq = torch.from_numpy(f["explicit_seq"]).to(device)

    scr_exp = Scrambler(sequence=seq, binary=True, dtype=torch.float64, device=device)
    assert torch.equal(scr_exp(bits), torch.from_numpy(f["scr_exp_bits"]).to(device))
    assert rel(scr_exp(llrs, binary=False), f["scr_exp_llrs"]) < 1e-12
    assert torch.equal(Descrambler(scr_exp, binary=True)(scr_exp(bits)), bits)

    scr_seed = Scrambler(seed=123, keep_batch_constant=False, binary=True, keep_state=True, device=device)
    assert torch.equal(Descrambler(scr_seed, binary=True)(scr_seed(bits)), bits)
    assert torch.allclose(Descrambler(scr_seed, binary=False)(scr_seed(llrs, binary=False)), llrs)

    scr_pusch = TB5GScrambler(n_rnti=4321, n_id=512, binary=True, channel_type="PUSCH",
                              dtype=torch.float64, device=device)
    out_p = scr_pusch(bits)
    assert torch.equal(out_p, torch.from_numpy(f["tb_pusch_bits"]).to(device))
    assert torch.equal(Descrambler(scr_pusch, binary=True)(out_p), bits)
    assert rel(Descrambler(scr_pusch, binary=False)(llrs), f["tb_pusch_llrs"]) < 1e-12

    scr_pdsch = TB5GScrambler(n_rnti=4321, n_id=512, binary=True, channel_type="PDSCH",
                              codeword_index=1, dtype=torch.float64, device=device)
    assert torch.equal(scr_pdsch(bits), torch.from_numpy(f["tb_pdsch_cw1"]).to(device))

    scr_ms = TB5GScrambler(n_rnti=[100, 200], n_id=[10, 20], binary=True, channel_type="PUSCH",
                           dtype=torch.float64, device=device)
    assert torch.equal(scr_ms(bits), torch.from_numpy(f["tb_ms_bits"]).to(device))
    assert rel(Descrambler(scr_ms, binary=False)(llrs), f["tb_ms_llrs"]) < 1e-12


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_interleavers_match_sionna(device):
    f = load("phy/fec/scrambling_interleaving_utils.npz")
    x_rc = torch.from_numpy(f["x_rc"]).to(device)
    rc = RowColumnInterleaver(row_depth=5, axis=-1)
    y_rc = rc(x_rc)
    assert torch.equal(y_rc, torch.from_numpy(f["rc_out"]).to(device))
    assert torch.equal(Deinterleaver(rc)(y_rc), x_rc)

    x_3d = torch.from_numpy(f["x_3d"]).to(device)
    ri_const = RandomInterleaver(seed=77, keep_batch_constant=True, axis=-1)
    y_c = ri_const(x_3d)
    assert torch.equal(y_c, torch.from_numpy(f["ri_const_out"]).to(device))
    assert torch.equal(Deinterleaver(ri_const)(y_c), x_3d)
    assert ri_const.find_s_min(seed=77, seq_length=32) == int(f["ri_s_min"])

    ri_var = RandomInterleaver(seed=77, keep_batch_constant=False, axis=1)
    y_v = ri_var(x_3d)
    assert torch.equal(y_v, torch.from_numpy(f["ri_var_out"]).to(device))
    assert torch.equal(Deinterleaver(ri_var)(y_v), x_3d)

    x_t40 = torch.from_numpy(f["x_t40"]).to(device)
    x_t75 = torch.from_numpy(f["x_t75"]).to(device)
    ti = Turbo3GPPInterleaver(axis=-1)
    y40, y75 = ti(x_t40), ti(x_t75)
    assert torch.equal(y40, torch.from_numpy(f["ti_40_out"]).to(device))
    assert torch.equal(y75, torch.from_numpy(f["ti_75_out"]).to(device))
    assert torch.equal(Deinterleaver(ti)(y40), x_t40)
    assert torch.equal(Deinterleaver(ti)(y75), x_t75)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_fec_utils_match_sionna(device):
    f = load("phy/fec/scrambling_interleaving_utils.npz")
    mu = torch.from_numpy(f["mu"]).to(device)
    mi = torch.from_numpy(f["mi"]).to(device)
    llr_u = torch.from_numpy(f["llr_u"]).to(device)
    s_u = torch.from_numpy(f["s_u"]).to(device)
    bin_t = torch.from_numpy(f["bin_t"]).to(device)
    int_t = torch.from_numpy(f["int_t"]).to(device)
    mod_f = torch.from_numpy(f["mod_f"]).to(device)

    assert rel(j_fun(mu), f["j_mu"]) < 1e-12
    assert rel(j_fun_inv(mi), f["j_inv_mi"]) < 1e-12
    assert rel(llr2mi(llr_u, s_u, reduce_dims=True), f["llr2mi_all"]) < 1e-12
    assert rel(llr2mi(llr_u, s_u, reduce_dims=False), f["llr2mi_last"]) < 1e-12
    assert torch.equal(bin2int(bin_t), torch.from_numpy(f["bin2int_t"]).to(device))
    assert bin2int([1, 0, 1]) == 5 and bin2int([]) is None
    assert torch.equal(int2bin(int_t, 6), torch.from_numpy(f["int2bin_t"]).to(device))
    assert int2bin(5, 4) == [0, 1, 0, 1]
    assert torch.equal(int_mod_2(mod_f), torch.from_numpy(f["mod_f_out"]).to(device))

    # Statistical check for GaussianPriorSource
    gen = torch.Generator(device=device).manual_seed(42)
    src = GaussianPriorSource(dtype=torch.float64, device=device, generator=gen)
    sample = src((100_000,), no=0.5)
    # no = 0.5 -> sigma_llr^2 = 8, mu_llr = -4
    assert abs(sample.mean().item() - (-4.0)) < 0.05
    assert abs(sample.var().item() - 8.0) < 0.15

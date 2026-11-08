"""Tests for the system-level parts of `phy/utils/misc` and `phy/nr/utils`,
compared with Sionna 2.2.1 (`fixtures/phy/utils/misc_sys.npz`)."""

import numpy as np
import pytest
import torch
from conftest import load

from sionna_rs.phy.nr.utils import CodedAWGNChannelNR, MCSDecoderNR, TransportBlockNR
from sionna_rs.phy.utils import (DeepUpdateDict, SingleLinkChannel, SplineGriddataInterpolation,
                                 dict_keys_to_int, scalar_to_shaped_tensor, sim_ber, to_list)


@pytest.fixture(scope="module")
def f():
    return load("phy/utils/misc_sys.npz")


def test_spline_and_griddata_interpolation_match_sionna(f):
    pytest.importorskip("scipy")
    interp = SplineGriddataInterpolation()
    args = (f["cbs"], f["snr"], f["cbs_i"], f["snr_i"])
    for degree in (1, 3):
        out = interp.struct(f["bler"], *args, spline_degree=degree)
        np.testing.assert_allclose(out, f[f"struct_{degree}"], rtol=1e-12, atol=0)
    out = interp.struct(f["bler"][:, :-1], f["cbs"], f["snr"][:-1], f["cbs_i"], f["snr_i"])
    np.testing.assert_allclose(out, f["struct_nozero"], rtol=1e-12)
    assert not interp.struct(np.zeros((5, 8)), *args).any()
    with pytest.raises(ValueError, match="Too few points"):
        interp.struct(f["bler"][:1], f["cbs"][:1], f["snr"], f["cbs_i"], f["snr_i"])
    for method in ("linear", "nearest"):
        out = interp.unstruct(f["us_z"], f["us_x"], f["us_y"], f["us_x_i"], f["us_y_i"],
                              griddata_method=method)
        np.testing.assert_allclose(out, f[f"unstruct_{method}"], rtol=1e-12, equal_nan=True)


@pytest.mark.parametrize("table", [1, 2, 3])
@pytest.mark.parametrize("category", [0, 1])
def test_mcs_decoder_matches_sionna(f, table, category):
    m, r = MCSDecoderNR()(torch.arange(0, 28), table, category, check_index_validity=False)
    assert np.array_equal(m.numpy(), f[f"mcs_t{table}_c{category}_m"])
    assert np.array_equal(r.numpy(), f[f"mcs_t{table}_c{category}_r"])


def test_mcs_decoder_with_tensor_settings(f):
    m, r = MCSDecoderNR()(torch.tensor([3, 9, 15]), torch.tensor([1, 2, 3]),
                          torch.tensor([0, 1, 0]), check_index_validity=False,
                          transform_precoding=True, pi2bpsk=True)
    assert np.array_equal(m.numpy(), f["mcs_mixed_m"])
    assert np.array_equal(r.numpy(), f["mcs_mixed_r"])
    with pytest.raises(ValueError, match="PUSCH"):
        MCSDecoderNR()(3, 1, 2)
    with pytest.raises(ValueError, match="values in"):
        MCSDecoderNR()(torch.tensor([3]), 1, torch.tensor([2]))


def test_transport_block_matches_sionna(f):
    args = [torch.from_numpy(f[k]) for k in ("tb_mod", "tb_rate", "tb_coded")]
    tb, cb, num_cb = TransportBlockNR().transport_block_size(*args)
    assert np.array_equal(tb.numpy(), f["tb_size"])
    assert np.array_equal(cb.numpy(), f["tb_cb_size"])
    assert np.array_equal(num_cb.numpy(), f["tb_num_cb"])
    cb2, num_cb2 = TransportBlockNR()(*args)
    assert torch.equal(cb2, cb) and torch.equal(num_cb2, num_cb)


def test_coded_awgn_channel(f):
    for (m, k, r), n in zip(f["channel_settings"], f["channel_num_coded_bits"]):
        assert CodedAWGNChannelNR(int(m), int(k), r).num_coded_bits == n
    channel = CodedAWGNChannelNR(4, 300, 0.5, generator=torch.Generator().manual_seed(0))
    bits, bits_hat = channel(32, 8.0)
    assert bits.shape == bits_hat.shape == (32, 300)
    assert torch.equal(bits, bits_hat)  # far above the waterfall
    ber, bler = sim_ber(lambda batch_size, ebno_db: channel(batch_size, ebno_db),
                        [-4.0], batch_size=32, max_mc_iter=1, verbose=False)
    assert ber.item() > 0.2 and bler.item() == 1.0  # far below it
    with pytest.raises(ValueError, match="positive"):
        channel.num_info_bits = 0
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        channel.target_coderate = 1.5
    with pytest.raises(TypeError):
        SingleLinkChannel(2, 10, 0.5)  # abstract


def test_small_helpers():
    assert to_list(None) is None and to_list("ab") == ["ab"] and to_list(3) == [3]
    assert to_list((1, 2)) == [1, 2]
    assert dict_keys_to_int({"1": "a", "x": "b"}) == {1: "a", "x": "b"}
    assert dict_keys_to_int(5) == 5
    assert torch.equal(scalar_to_shaped_tensor(2, torch.int32, [2, 3]),
                       torch.full((2, 3), 2, dtype=torch.int32))
    assert scalar_to_shaped_tensor(torch.tensor(1.5), torch.float64, [4]).dtype == torch.float64
    with pytest.raises(ValueError, match="Inconsistent shape"):
        scalar_to_shaped_tensor(torch.ones(3), torch.float32, [4])
    d = DeepUpdateDict({"a": {"x": 1, "y": 2}, "b": {"z": 3}, "c": 4})
    d.deep_update({"a": {"y": 20, "w": 5}, "b": {"q": 1}, "c": {"n": 1}}, stop_at_keys="b")
    assert d == {"a": {"x": 1, "y": 20, "w": 5}, "b": {"q": 1}, "c": {"n": 1}}

"""Tests for `sionna_rs.sys.effective_sinr` verified directly against native `sionna.sys`."""

import json

import pytest
import torch

pytest.importorskip("sionna.sys")
from sionna.sys import EESM as RefEESM

from sionna_rs.sys.effective_sinr import EESM, EffectiveSINR

DEVICES = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]
DTYPES = [
    (torch.float32, "single"),
    (torch.float64, "double"),
]


class TestEESM:
    def test_effective_sinr_is_abstract_module(self):
        assert issubclass(EffectiveSINR, torch.nn.Module)
        assert issubclass(EESM, EffectiveSINR)
        with pytest.raises(TypeError):
            EffectiveSINR()

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("dtype,precision", DTYPES)
    @pytest.mark.parametrize("per_stream", [False, True])
    def test_matches_sionna_random_masked(self, device, dtype, precision, per_stream):
        gen = torch.Generator(device="cpu").manual_seed(303)
        batch_size, num_sym, num_sc, num_ut, num_streams = 8, 4, 16, 12, 3

        sinr = (torch.rand(batch_size, num_sym, num_sc, num_ut, num_streams, dtype=dtype, generator=gen) * 15.0).to(device)
        mask = torch.randint(
            0, 2, (batch_size, num_sym, num_sc, num_ut, num_streams), generator=gen
        ).to(device=device, dtype=dtype)
        sinr = sinr * mask
        # Force some users/streams to be completely unscheduled.
        sinr[:, :, :, 0, :] = 0.0
        sinr[:, :, :, 1, 0] = 0.0

        mcs = torch.randint(0, 28, (batch_size, num_ut), dtype=torch.int32, generator=gen).to(device)
        mcs[:, 0] = -1  # negative placeholder for unscheduled user
        table_idx = torch.randint(1, 3, (batch_size, num_ut), dtype=torch.int32, generator=gen).to(device)

        rs_eesm = EESM(sinr_eff_min_db=-30.0, sinr_eff_max_db=30.0, dtype=dtype, device=device)
        ref_eesm = RefEESM(
            sinr_eff_min_db=-30.0, sinr_eff_max_db=30.0, precision=precision, device=device
        )

        actual = rs_eesm(sinr, mcs, mcs_table_index=table_idx, per_stream=per_stream)
        expected = ref_eesm(sinr, mcs, mcs_table_index=table_idx, per_stream=per_stream)

        assert actual.dtype == dtype
        assert actual.device == expected.device
        if dtype == torch.float32:
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=5e-5)
        else:
            torch.testing.assert_close(actual, expected)
        # Unscheduled user must be exactly 0.
        assert torch.all(actual[:, 0] == 0)

    @pytest.mark.parametrize("device", DEVICES)
    def test_unbatched_and_scalar_mcs_matches_sionna(self, device):
        gen = torch.Generator(device="cpu").manual_seed(404)
        sinr = (torch.rand(4, 12, 5, 2, generator=gen) * 10.0).to(device)

        rs_eesm = EESM(device=device)
        ref_eesm = RefEESM(precision="single", device=device)

        actual = rs_eesm(sinr, mcs_index=10, mcs_table_index=2, mcs_category=1)
        expected = ref_eesm(sinr, mcs_index=10, mcs_table_index=2, mcs_category=1)
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("device", DEVICES)
    def test_unused_resources_and_clamping_match_sionna(self, device):
        rs_eesm = EESM(sinr_eff_min_db=-10.0, sinr_eff_max_db=10.0, device=device)
        ref_eesm = RefEESM(
            sinr_eff_min_db=-10.0, sinr_eff_max_db=10.0, precision="single", device=device
        )

        # Zero SINR -> 0; tiny SINR -> clamped at min; huge SINR -> clamped at max.
        sinr = torch.zeros(1, 2, 4, 3, 1, device=device)
        sinr[..., 1, :] = 1e-6
        sinr[..., 2, :] = 1e4
        mcs = torch.zeros(1, 3, dtype=torch.int32, device=device)

        actual = rs_eesm(sinr, mcs)
        expected = ref_eesm(sinr, mcs)
        torch.testing.assert_close(actual, expected)
        assert actual[0, 0].item() == 0.0

    @pytest.mark.parametrize("device", DEVICES)
    def test_default_beta_table_contract(self, device):
        eesm = EESM(device=device)
        eesm.calibrate()  # no-op hook
        assert set(eesm.beta_table["index"]) == {1, 2}
        assert {idx: len(row) for idx, row in eesm.beta_table["index"].items()} == {
            1: 29,
            2: 28,
        }
        assert eesm.validate_beta_table() is True

        ref_eesm = RefEESM(precision="single", device=device)
        torch.testing.assert_close(eesm.beta_tensor, ref_eesm.beta_tensor)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("table_index", [0, 3, 4])
    def test_unsupported_mcs_table_index_raises(self, device, table_index):
        eesm = EESM(device=device)
        sinr = torch.ones(1, 2, 4, 1, 1, device=device)
        mcs = torch.zeros(1, 1, dtype=torch.int32, device=device)
        with pytest.raises(ValueError, match="mcs_table_index"):
            eesm(sinr, mcs, mcs_table_index=table_index)

    @pytest.mark.parametrize(
        "betas",
        [[], [1.0, 0.0], [1.0, -1.0], [1.0, float("inf")], [1.0, "bad"]],
    )
    def test_invalid_beta_table_raises(self, tmp_path, betas):
        path = tmp_path / "betas.json"
        path.write_text(json.dumps({"index": {"1": betas}}))
        with pytest.raises(ValueError, match="non-empty|finite positive"):
            EESM(load_beta_table_from=str(path))

    @pytest.mark.parametrize("device", DEVICES)
    def test_custom_noncontiguous_beta_table_matches_sionna(self, device, tmp_path):
        path = tmp_path / "betas.json"
        path.write_text(json.dumps({"index": {"1": [1.5, 2.5], "3": [4.0, 5.0]}}))

        rs_eesm = EESM(load_beta_table_from=str(path), device=device)
        ref_eesm = RefEESM(load_beta_table_from=str(path), precision="single", device=device)

        sinr = torch.full((1, 2, 4, 2, 1), 3.0, device=device)
        mcs = torch.tensor([[0, 1]], dtype=torch.int32, device=device)

        actual = rs_eesm(sinr, mcs, mcs_table_index=3)
        expected = ref_eesm(sinr, mcs, mcs_table_index=3)
        torch.testing.assert_close(actual, expected)

        with pytest.raises(ValueError, match="mcs_table_index"):
            rs_eesm(sinr, mcs, mcs_table_index=2)

    @pytest.mark.parametrize("device", DEVICES)
    def test_compiled(self, device):
        eesm = EESM(device=device)
        compiled = torch.compile(eesm)
        sinr = torch.rand(2, 4, 8, 4, 2, device=device) * 10.0
        mcs = torch.randint(0, 27, (2, 4), dtype=torch.int32, device=device)
        actual = compiled(sinr, mcs, mcs_table_index=1)
        expected = eesm(sinr, mcs, mcs_table_index=1)
        torch.testing.assert_close(actual, expected)

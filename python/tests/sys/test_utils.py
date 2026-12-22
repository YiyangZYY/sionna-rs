"""Tests for `sionna_rs.sys.utils` verified directly against native `sionna.sys.utils`."""

import pytest
import torch

pytest.importorskip("sionna.sys")
from sionna.sys import utils as ref_utils

from sionna_rs.sys import utils as rs_utils

DEVICES = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]
DTYPES = [
    (torch.float32, "single"),
    (torch.float64, "double"),
]


class TestIsScheduledInSlot:
    @pytest.mark.parametrize("device", DEVICES)
    def test_from_sinr_matches_sionna(self, device):
        gen = torch.Generator(device="cpu").manual_seed(42)
        sinr = torch.rand(2, 14, 52, 4, 2, generator=gen).to(device)
        sinr[:, :, :, 1, :] = 0.0
        sinr[0, :, :, 3, :] = 0.0

        actual = rs_utils.is_scheduled_in_slot(sinr=sinr)
        expected = ref_utils.is_scheduled_in_slot(sinr=sinr)
        assert actual.dtype == torch.bool
        assert actual.device == expected.device
        assert torch.equal(actual, expected)

    @pytest.mark.parametrize("device", DEVICES)
    def test_from_num_allocated_re_matches_sionna(self, device):
        num_re = torch.tensor(
            [[10, 0, 5, 8], [0, 12, 3, 0]], dtype=torch.int32, device=device
        )
        actual = rs_utils.is_scheduled_in_slot(num_allocated_re=num_re)
        expected = ref_utils.is_scheduled_in_slot(num_allocated_re=num_re)
        assert torch.equal(actual, expected)

    def test_invalid_arguments_raise(self):
        t = torch.ones(1, 2, 3, 2, 1)
        with pytest.raises(ValueError, match="Exactly one"):
            rs_utils.is_scheduled_in_slot()
        with pytest.raises(ValueError, match="Exactly one"):
            rs_utils.is_scheduled_in_slot(sinr=t, num_allocated_re=torch.ones(1, 2))


class TestGetPathloss:
    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("dtype,precision", DTYPES)
    @pytest.mark.parametrize("batch_shape", [(), (2,)])
    def test_without_association_matches_sionna(self, device, dtype, precision, batch_shape):
        cdtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        gen = torch.Generator(device="cpu").manual_seed(123)
        h_freq = torch.randn(
            *batch_shape, 4, 2, 3, 4, 14, 16, dtype=cdtype, generator=gen
        ).to(device)

        actual_all, actual_serv = rs_utils.get_pathloss(h_freq, dtype=dtype)
        expected_all, expected_serv = ref_utils.get_pathloss(h_freq, precision=precision)

        assert actual_serv is None
        assert expected_serv is None
        assert actual_all.dtype == dtype
        assert actual_all.device == h_freq.device
        torch.testing.assert_close(actual_all, expected_all)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("dtype,precision", DTYPES)
    @pytest.mark.parametrize(
        "association",
        [
            torch.eye(4, 4, dtype=torch.int32),
            torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=torch.int32),
            torch.tensor([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=torch.int32),
        ],
        ids=["square", "uplink", "downlink"],
    )
    def test_with_association_matches_sionna(self, device, dtype, precision, association):
        num_rx, num_tx = association.shape
        cdtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        gen = torch.Generator(device="cpu").manual_seed(456)
        h_freq = torch.randn(
            2, num_rx, 2, num_tx, 2, 6, 12, dtype=cdtype, generator=gen
        ).to(device)

        # Keep association on CPU to test cross-device handling when device == "cuda".
        actual_all, actual_serv = rs_utils.get_pathloss(
            h_freq, rx_tx_association=association, dtype=dtype
        )
        expected_all, expected_serv = ref_utils.get_pathloss(
            h_freq, rx_tx_association=association, precision=precision
        )

        assert actual_serv.device == h_freq.device
        torch.testing.assert_close(actual_all, expected_all)
        torch.testing.assert_close(actual_serv, expected_serv)

    @pytest.mark.parametrize("device", DEVICES)
    def test_invalid_association_raises(self, device):
        h_freq = torch.randn(2, 3, 1, 3, 2, 4, 8, dtype=torch.complex64, device=device)

        non_binary = torch.eye(3, 3, dtype=torch.int32)
        non_binary[0, 0] = 2
        with pytest.raises(ValueError, match="binary"):
            rs_utils.get_pathloss(h_freq, rx_tx_association=non_binary)

        incomplete = torch.eye(3, 3, dtype=torch.int32)
        incomplete[0, 0] = 0
        with pytest.raises(ValueError, match="one serving link per user"):
            rs_utils.get_pathloss(h_freq, rx_tx_association=incomplete)

    @pytest.mark.parametrize("device", DEVICES)
    def test_compiles_fullgraph(self, device):
        association = torch.tensor([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=torch.int32)

        @torch.compile(fullgraph=True, dynamic=True)
        def compiled_fn(h):
            return rs_utils.get_pathloss(h, rx_tx_association=association)

        for batch_size in (2, 3):
            h = torch.randn(batch_size, 2, 1, 4, 2, 4, 12, dtype=torch.complex64, device=device)
            actual = compiled_fn(h)
            expected = ref_utils.get_pathloss(h, rx_tx_association=association, precision="single")
            torch.testing.assert_close(actual[0], expected[0])
            torch.testing.assert_close(actual[1], expected[1])


class TestSpreadAcrossSubcarriers:
    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("dtype,precision", DTYPES)
    @pytest.mark.parametrize("num_tx", [None, 2])
    def test_matches_sionna(self, device, dtype, precision, num_tx):
        gen = torch.Generator(device="cpu").manual_seed(789)
        batch_size, num_ofdm_sym, num_subcarriers, num_ut, num_streams = 2, 14, 24, 4, 2

        tx_power_per_ut = torch.rand(
            batch_size, num_ofdm_sym, num_ut, dtype=dtype, generator=gen
        ).to(device)
        is_scheduled = (
            torch.rand(
                batch_size, num_ofdm_sym, num_subcarriers, num_ut, num_streams, generator=gen
            )
            > 0.3
        ).to(device)
        # Leave one user completely unscheduled to test zero-division safety.
        is_scheduled[:, :, :, 1, :] = False

        actual = rs_utils.spread_across_subcarriers(
            tx_power_per_ut, is_scheduled, num_tx=num_tx, dtype=dtype
        )
        expected = ref_utils.spread_across_subcarriers(
            tx_power_per_ut, is_scheduled, num_tx=num_tx, precision=precision
        )

        assert actual.dtype == dtype
        assert actual.device == tx_power_per_ut.device
        torch.testing.assert_close(actual, expected)

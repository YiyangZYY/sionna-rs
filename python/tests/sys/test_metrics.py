"""Tests for `sionna_rs.sys.metrics` verified directly against native `sionna.sys.metrics`."""

import pytest
import torch

pytest.importorskip("sionna.sys")
from sionna.sys import metrics as ref_metrics

from sionna_rs.sys import metrics as rs_metrics

DEVICES = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]
DTYPES = [
    (torch.float32, "single"),
    (torch.float64, "double"),
]


class TestSysMetrics:
    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("dtype,precision", DTYPES)
    def test_coupling_loss_and_received_power_match_sionna(self, device, dtype, precision):
        path_gain = torch.tensor([-120.5, -100.0, -87.25], device=device)

        actual_cl = rs_metrics.coupling_loss_db(path_gain, dtype=dtype, device=device)
        expected_cl = ref_metrics.coupling_loss_db(path_gain, precision=precision, device=device)
        assert actual_cl.dtype == dtype
        assert actual_cl.device == expected_cl.device
        torch.testing.assert_close(actual_cl, expected_cl)

        actual_rx = rs_metrics.received_power_dbm(46.0, actual_cl, dtype=dtype)
        expected_rx = ref_metrics.received_power_dbm(46.0, expected_cl, precision=precision)
        torch.testing.assert_close(actual_rx, expected_rx)

        # Scalar input
        actual_scalar = rs_metrics.coupling_loss_db(-115.0, dtype=dtype, device=device)
        expected_scalar = ref_metrics.coupling_loss_db(-115.0, precision=precision, device=device)
        torch.testing.assert_close(actual_scalar, expected_scalar)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("dtype,precision", DTYPES)
    def test_serving_indices_and_sir_match_sionna(self, device, dtype, precision):
        gen = torch.Generator(device="cpu").manual_seed(101)
        cl = (80.0 + 60.0 * torch.rand(3, 5, 7, generator=gen)).to(device=device, dtype=dtype)

        actual_serving = rs_metrics.serving_indices(cl)
        expected_serving = ref_metrics.serving_indices(cl)
        assert torch.equal(actual_serving, expected_serving)

        actual_sir = rs_metrics.geometry_sir_db(cl, dtype=dtype)
        expected_sir = ref_metrics.geometry_sir_db(cl, precision=precision)
        torch.testing.assert_close(actual_sir, expected_sir)

        actual_wb = rs_metrics.wideband_sir_db(cl, dtype=dtype)
        expected_wb = ref_metrics.wideband_sir_db(cl, precision=precision)
        torch.testing.assert_close(actual_wb, expected_wb)
        torch.testing.assert_close(actual_wb, actual_sir)

        # Explicit non-minimum serving index
        custom_serving = torch.zeros(3, 5, dtype=torch.int64, device=device)
        actual_custom = rs_metrics.geometry_sir_db(cl, serving=custom_serving, dtype=dtype)
        expected_custom = ref_metrics.geometry_sir_db(
            cl, serving=custom_serving, precision=precision
        )
        torch.testing.assert_close(actual_custom, expected_custom)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("offset", [-10000.0, 10000.0])
    def test_sir_numerical_stability_matches_sionna(self, device, offset):
        cl = torch.tensor([[0.0, 10.0, 20.0], [0.0, 100.0, 1000.0]], device=device)
        actual = rs_metrics.geometry_sir_db(cl + offset, dtype=torch.float32, device=device)
        expected = ref_metrics.geometry_sir_db(cl + offset, precision="single", device=device)
        assert torch.all(torch.isfinite(actual))
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("dtype,precision", DTYPES)
    def test_geometry_sinr_matches_sionna(self, device, dtype, precision):
        gen = torch.Generator(device="cpu").manual_seed(202)
        cl = (90.0 + 40.0 * torch.rand(4, 6, 5, generator=gen)).to(device=device, dtype=dtype)

        actual = rs_metrics.geometry_sinr_db(
            cl,
            tx_power_dbm=46.0,
            bandwidth_hz=20e6,
            noise_figure_db=9.0,
            dtype=dtype,
        )
        expected = ref_metrics.geometry_sinr_db(
            cl,
            tx_power_dbm=46.0,
            bandwidth_hz=20e6,
            noise_figure_db=9.0,
            precision=precision,
        )
        assert actual.dtype == dtype
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("bandwidth_hz", [1e-30, 1e30])
    def test_geometry_sinr_extreme_bandwidth_matches_sionna(self, device, bandwidth_hz):
        actual = rs_metrics.geometry_sinr_db(
            [[10000.0]],
            tx_power_dbm=46.0,
            bandwidth_hz=bandwidth_hz,
            noise_figure_db=9.0,
            dtype=torch.float32,
            device=device,
        )
        expected = ref_metrics.geometry_sinr_db(
            [[10000.0]],
            tx_power_dbm=46.0,
            bandwidth_hz=bandwidth_hz,
            noise_figure_db=9.0,
            precision="single",
            device=device,
        )
        assert torch.all(torch.isfinite(actual))
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("bandwidth_hz", [0.0, -1.0, float("nan"), float("inf"), []])
    def test_geometry_sinr_rejects_invalid_bandwidth(self, device, bandwidth_hz):
        with pytest.raises(ValueError, match="finite, positive"):
            rs_metrics.geometry_sinr_db(
                [[100.0, 110.0]],
                tx_power_dbm=46.0,
                bandwidth_hz=bandwidth_hz,
                noise_figure_db=9.0,
                device=device,
            )

    @pytest.mark.parametrize("device", DEVICES)
    def test_geometry_sinr_compiles_fullgraph(self, device):
        @torch.compile(fullgraph=True)
        def compiled_fn(cl, tx_power, bw, nf):
            return rs_metrics.geometry_sinr_db(cl, tx_power, bw, nf)

        cl = torch.tensor([[100.0, 110.0, 120.0]], device=device)
        tx = torch.tensor(46.0, device=device)
        bw = torch.tensor(20e6, device=device)
        nf = torch.tensor(9.0, device=device)
        actual = compiled_fn(cl, tx, bw, nf)
        expected = ref_metrics.geometry_sinr_db(cl, tx, bw, nf, precision="single")
        torch.testing.assert_close(actual, expected)

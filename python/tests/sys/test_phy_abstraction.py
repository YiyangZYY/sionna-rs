"""Tests for `sionna_rs.sys.phy_abstraction` verified directly against native `sionna.sys`."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import torch

pytest.importorskip("sionna.sys")
from sionna.sys import PHYAbstraction as RefPHYAbstraction

from sionna_rs.phy.nr.utils import MCSDecoderNR, calculate_tb_size
from sionna_rs.phy.utils import SingleLinkChannel
from sionna_rs.sys.phy_abstraction import PHYAbstraction

DEVICES = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]
DTYPES = [
    (torch.float32, "single"),
    (torch.float64, "double"),
]


class _DeterministicChannel(SingleLinkChannel):
    """Fast deterministic SingleLinkChannel for testing `new_bler_table`."""

    def __init__(self, error_threshold_db: float = 5.0, **kwargs):
        super().__init__(None, None, None, **kwargs)
        self._threshold_db = error_threshold_db

    def forward(self, batch_size: int, ebno_db: float):
        bits = torch.zeros(batch_size, self.num_info_bits, dtype=self.dtype, device=self.device)
        ebno_val = float(ebno_db.item()) if isinstance(ebno_db, torch.Tensor) else float(ebno_db)
        if ebno_val < self._threshold_db:
            bits_hat = torch.ones_like(bits)
        else:
            bits_hat = torch.zeros_like(bits)
        return bits, bits_hat


@pytest.fixture(scope="module")
def default_tables_cpu():
    rs = PHYAbstraction(dtype=torch.float32, device="cpu")
    ref = RefPHYAbstraction(precision="single", device="cpu")
    return rs, ref


class TestPHYAbstraction:
    def test_is_nn_module_and_interp_tables_match_sionna(self, default_tables_cpu):
        rs, ref = default_tables_cpu
        assert isinstance(rs, torch.nn.Module)
        assert rs.validate_bler_table() is True
        assert rs.bler_table_interp.shape == ref.bler_table_interp.shape
        assert rs.snr_table_interp.shape == ref.snr_table_interp.shape
        torch.testing.assert_close(rs.bler_table_interp, ref.bler_table_interp)
        torch.testing.assert_close(
            rs.snr_table_interp, ref.snr_table_interp, equal_nan=True
        )

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("dtype,precision", DTYPES)
    def test_get_idx_from_grid_matches_sionna(self, device, dtype, precision):
        with pytest.warns(UserWarning):
            rs = PHYAbstraction(load_bler_tables_from="", dtype=dtype, device=device)
        with pytest.warns(UserWarning):
            ref = RefPHYAbstraction(
                load_bler_tables_from="", precision=precision, device=device
            )

        snr_vals = torch.tensor([-10.0, -5.0, 0.05, 12.34, 30.0, 50.0], dtype=dtype, device=device)
        cbs_vals = torch.tensor([1, 24, 500, 2000, 8448, 10000], dtype=dtype, device=device)

        torch.testing.assert_close(
            rs.get_idx_from_grid(snr_vals, "snr"),
            ref.get_idx_from_grid(snr_vals, "snr"),
        )
        torch.testing.assert_close(
            rs.get_idx_from_grid(cbs_vals, "cbs"),
            ref.get_idx_from_grid(cbs_vals, "cbs"),
        )
        # Scalar input follows object device
        scalar_idx = rs.get_idx_from_grid(5.0, "snr")
        assert scalar_idx.dtype == torch.int32
        assert scalar_idx.device == torch.device(device)
        torch.testing.assert_close(scalar_idx, ref.get_idx_from_grid(5.0, "snr"))

        with pytest.raises(ValueError, match="which"):
            rs.get_idx_from_grid(5.0, "invalid")

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("dtype,precision", DTYPES)
    def test_get_bler_matches_sionna(self, device, dtype, precision):
        rs = PHYAbstraction(dtype=dtype, device=device)
        ref = RefPHYAbstraction(precision=precision, device=device)

        # Scalar inputs
        torch.testing.assert_close(
            rs.get_bler(10, 1, 0, 500, 10.0),
            ref.get_bler(10, 1, 0, 500, 10.0),
        )

        # Batched tensor inputs across categories, tables, MCS, CBS, SNR
        gen = torch.Generator(device="cpu").manual_seed(123)
        shape = [12, 10]
        snr_db = (torch.rand(shape, dtype=dtype, generator=gen) * 25.0 - 2.0).to(device)
        snr = torch.pow(torch.tensor(10.0, dtype=dtype, device=device), snr_db / 10.0)
        table_idx = torch.randint(1, 3, shape, dtype=torch.int32, generator=gen).to(device)
        mcs = torch.randint(0, 28, shape, dtype=torch.int32, generator=gen).to(device)
        cbs = torch.randint(24, 8448, shape, dtype=torch.int32, generator=gen).to(device)
        category = torch.randint(0, 2, shape, dtype=torch.int32, generator=gen).to(device)

        actual = rs.get_bler(mcs, table_idx, category, cbs, snr)
        expected = ref.get_bler(mcs, table_idx, category, cbs, snr)
        assert actual.dtype == dtype
        assert actual.device == expected.device
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("device", DEVICES)
    def test_cbs_above_simulated_range_clamps_to_boundary(self, device):
        rs = PHYAbstraction(device=device)
        bler_2000 = rs.get_bler(10, 1, 0, 2000, 2.0)
        bler_8448 = rs.get_bler(10, 1, 0, 8448, 2.0)
        torch.testing.assert_close(bler_2000, bler_8448)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("dtype,precision", DTYPES)
    def test_forward_sinr_deterministic_outputs_match_sionna(self, device, dtype, precision):
        rs = PHYAbstraction(dtype=dtype, device=device)
        ref = RefPHYAbstraction(precision=precision, device=device)

        gen = torch.Generator(device="cpu").manual_seed(77)
        batch_size, num_sym, num_sc, num_ut, num_streams = 3, 4, 12, 6, 2
        sinr = (torch.rand(batch_size, num_sym, num_sc, num_ut, num_streams, dtype=dtype, generator=gen) * 50.0).to(device)
        # Mark user 0 as unscheduled
        sinr[..., 0, :] = 0.0
        mcs = torch.randint(3, 18, (batch_size, num_ut), dtype=torch.int32, generator=gen).to(device)

        rs_bits, rs_harq, rs_sinr_eff, rs_tbler, rs_bler = rs(
            mcs, sinr=sinr, mcs_table_index=1, mcs_category=0
        )
        ref_bits, ref_harq, ref_sinr_eff, ref_tbler, ref_bler = ref(
            mcs, sinr=sinr, mcs_table_index=1, mcs_category=0
        )

        torch.testing.assert_close(rs_sinr_eff, ref_sinr_eff)
        torch.testing.assert_close(rs_bler, ref_bler)
        torch.testing.assert_close(rs_tbler, ref_tbler)

        # Unscheduled user conventions
        assert (rs_harq[:, 0] == -1).all()
        assert (rs_bits[:, 0] == 0).all()
        assert (rs_bler[:, 0] == -1.0).all()
        assert (rs_tbler[:, 0] == -1.0).all()

        # Scheduled users have HARQ in {0, 1} and bits > 0 iff ACK
        sched_harq = rs_harq[:, 1:]
        sched_bits = rs_bits[:, 1:]
        assert ((sched_harq == 0) | (sched_harq == 1)).all()
        assert (sched_bits[sched_harq == 1] > 0).all()
        assert (sched_bits[sched_harq == 0] == 0).all()

    @pytest.mark.parametrize("device", DEVICES)
    def test_forward_sinr_eff_and_generator_reproducibility(self, device):
        gen_a = torch.Generator(device=device).manual_seed(999)
        gen_b = torch.Generator(device=device).manual_seed(999)
        rs_a = PHYAbstraction(device=device, generator=gen_a)
        rs_b = PHYAbstraction(device=device, generator=gen_b)
        ref = RefPHYAbstraction(precision="single", device=device)

        mcs = torch.tensor([[5, 10, 15, 20]], dtype=torch.int32, device=device)
        sinr_eff = torch.tensor([[2.0, 5.0, 12.0, 30.0]], dtype=torch.float32, device=device)
        num_re = torch.tensor([[100, 200, 0, 300]], dtype=torch.int32, device=device)

        out_a = rs_a(mcs, sinr_eff=sinr_eff, num_allocated_re=num_re, mcs_table_index=2, mcs_category=1)
        out_b = rs_b(mcs, sinr_eff=sinr_eff, num_allocated_re=num_re, mcs_table_index=2, mcs_category=1)
        _, _, ref_sinr_eff, ref_tbler, ref_bler = ref(
            mcs, sinr_eff=sinr_eff, num_allocated_re=num_re, mcs_table_index=2, mcs_category=1
        )

        for a, b in zip(out_a, out_b):
            torch.testing.assert_close(a, b)
        torch.testing.assert_close(out_a[2], ref_sinr_eff)
        torch.testing.assert_close(out_a[3], ref_tbler)
        torch.testing.assert_close(out_a[4], ref_bler)

    @pytest.mark.parametrize("device", DEVICES)
    def test_num_decoded_bits_matches_tb_size(self, device):
        rs = PHYAbstraction(dtype=torch.float64, device=device)
        mcs_decoder = MCSDecoderNR(device=device)

        # The real table gives zero BLER at high SINR for both of these rows.
        # A gradient-enabled SINR selects the PyTorch reference lookup.
        mcs_index = torch.tensor([3, 26], dtype=torch.int32, device=device)
        num_re = torch.tensor([[256, 50000]], dtype=torch.int32, device=device)
        sinr_eff = torch.full((1, 2), 1e6, dtype=torch.float64, device=device, requires_grad=True)

        num_decoded_bits, harq, _, tbler, bler = rs(
            mcs_index.unsqueeze(0),
            sinr_eff=sinr_eff,
            num_allocated_re=num_re,
            mcs_table_index=1,
            mcs_category=0,
        )
        assert (bler == 0).all() and (tbler == 0).all()
        assert (harq == 1).all()

        mod_order, coderate = mcs_decoder(
            mcs_index, torch.ones_like(mcs_index), torch.zeros_like(mcs_index)
        )
        tb_size, cb_size, num_cb, *_ = calculate_tb_size(
            mod_order,
            coderate,
            num_coded_bits=mod_order * num_re[0],
            return_cw_length=False,
            device=device,
        )
        assert num_cb[0] == 1
        assert num_cb[1] > 1
        assert torch.equal(num_decoded_bits[0], tb_size)
        assert (num_decoded_bits[0] < num_cb * cb_size).all()

    @pytest.mark.parametrize("device", DEVICES)
    def test_missing_bler_row_is_inf_and_nack(self, device):
        rs = PHYAbstraction(device=device)
        ref = RefPHYAbstraction(precision="single", device=device)

        mcs = torch.tensor([0], dtype=torch.int32, device=device)
        sinr_eff = torch.tensor([1.0], device=device)
        num_re = torch.tensor([50000], dtype=torch.int32, device=device)

        rs_bits, rs_harq, _, rs_tbler, rs_bler = rs(
            mcs, sinr_eff=sinr_eff, num_allocated_re=num_re, mcs_table_index=1, mcs_category=0
        )
        ref_bits, ref_harq, _, ref_tbler, ref_bler = ref(
            mcs, sinr_eff=sinr_eff, num_allocated_re=num_re, mcs_table_index=1, mcs_category=0
        )

        assert torch.isinf(rs_bler).item() and torch.isinf(ref_bler).item()
        assert torch.isinf(rs_tbler).item() and torch.isinf(ref_tbler).item()
        assert rs_harq.item() == 0 == ref_harq.item()
        assert rs_bits.item() == 0 == ref_bits.item()

    def test_new_bler_table_write_append_and_load(self, tmp_path):
        path = tmp_path / "bler_test.json"
        filename = str(path)

        with pytest.warns(UserWarning):
            rs = PHYAbstraction(load_bler_tables_from="", device="cpu")

        channel = _DeterministicChannel(error_threshold_db=5.0, dtype=torch.float32, device="cpu")
        sim_set_1 = {"category": {0: {"index": {1: {"MCS": [10, 12]}}}}}
        table_1 = rs.new_bler_table(
            snr_dbs=[0.0, 20.0],
            cb_sizes=[50, 100],
            sim_set=sim_set_1,
            channel=channel,
            filename=filename,
            max_mc_iter=2,
            batch_size=4,
            verbose=False,
        )
        assert path.is_file() and path.stat().st_size > 0
        loaded = PHYAbstraction.load_table(filename)
        assert loaded == table_1

        # Append another MCS and verify existing entries remain intact
        sim_set_2 = {"category": {0: {"index": {1: {"MCS": [11]}}}}}
        rs.new_bler_table(
            snr_dbs=[0.0, 20.0],
            cb_sizes=[50, 100],
            sim_set=sim_set_2,
            channel=channel,
            filename=filename,
            write_mode="a",
            max_mc_iter=2,
            batch_size=4,
            verbose=False,
        )
        appended = PHYAbstraction.load_table(filename)
        assert set(appended["category"][0]["index"][1]["MCS"]) == {10, 11, 12}

    def test_plot_agg_backend(self, default_tables_cpu, tmp_path):
        rs, _ = default_tables_cpu
        save_dir = tmp_path / "plots"
        fignames = rs.plot(
            plot_subset={"category": {0: {"index": {1: {"MCS": [10, 14]}}}}},
            show=False,
            save_path=str(save_dir),
        )
        assert len(fignames) == 2
        for fname in fignames:
            assert (save_dir / fname.split("/")[-1]).is_file()

    def test_input_validation_errors(self, default_tables_cpu):
        rs, _ = default_tables_cpu
        mcs = torch.tensor([5], dtype=torch.int32)
        with pytest.raises(ValueError, match="Exactly one"):
            rs(mcs)
        with pytest.raises(ValueError, match="length 3"):
            rs.snr_db_interp_min_max_delta = (-5, 30)
        with pytest.raises(ValueError, match="length 3"):
            rs.cbs_interp_min_max_delta = (24, 8448)

    @pytest.mark.parametrize("device", DEVICES)
    def test_compiled_dynamic_num_ut(self, device):
        rs = PHYAbstraction(device=device)

        @torch.compile
        def step(mcs, sinr):
            return rs(mcs, sinr=sinr, mcs_table_index=1, mcs_category=0)

        for num_ut in (4, 3, 5):
            sinr = torch.rand(1, 2, 12, num_ut, 1, device=device) * 100.0
            mcs = torch.randint(3, 10, (1, num_ut), dtype=torch.int32, device=device)
            num_decoded_bits, harq_feedback, *_ = step(mcs, sinr)
            assert num_decoded_bits.shape == (1, num_ut)
            assert harq_feedback.shape == (1, num_ut)

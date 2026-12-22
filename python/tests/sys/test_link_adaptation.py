"""Tests for `sionna_rs.sys.link_adaptation` verified directly against native `sionna.sys`."""

import pytest
import torch

pytest.importorskip("sionna.sys")
from sionna.sys import (
    InnerLoopLinkAdaptation as RefILLA,
    OuterLoopLinkAdaptation as RefOLLA,
    PHYAbstraction as RefPHYAbstraction,
)

from sionna_rs.phy.utils import db_to_lin
from sionna_rs.sys.link_adaptation import (
    InnerLoopLinkAdaptation,
    OuterLoopLinkAdaptation,
)
from sionna_rs.sys.phy_abstraction import PHYAbstraction

DEVICES = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]
DTYPES = [
    (torch.float32, "single"),
    (torch.float64, "double"),
]


class TestInnerLoopLinkAdaptation:
    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("dtype,precision", DTYPES)
    def test_illa_sinr_matches_sionna(self, device, dtype, precision):
        rs_phy = PHYAbstraction(dtype=dtype, device=device)
        ref_phy = RefPHYAbstraction(precision=precision, device=device)

        rs_illa = InnerLoopLinkAdaptation(
            phy_abstraction=rs_phy, bler_target=0.1, fill_mcs_value=-1, dtype=dtype, device=device
        )
        ref_illa = RefILLA(
            phy_abstraction=ref_phy, bler_target=0.1, fill_mcs_value=-1, precision=precision, device=device
        )

        gen = torch.Generator(device="cpu").manual_seed(42)
        sinr_db = (torch.rand(2, 4, 12, 5, 2, dtype=dtype, generator=gen) * 30.0 - 3.0).to(device)
        sinr = db_to_lin(sinr_db, dtype=dtype, device=device)
        # Mark user 0 unscheduled
        sinr[..., 0, :] = 0.0

        actual = rs_illa(sinr=sinr, mcs_table_index=1, mcs_category=0)
        expected = ref_illa(sinr=sinr, mcs_table_index=1, mcs_category=0)

        assert actual.shape == expected.shape
        torch.testing.assert_close(actual.to(torch.int32), expected.to(torch.int32))
        assert (actual[:, 0] == -1).all()

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("mcs_category,mcs_table_index", [(0, 1), (0, 2), (1, 1), (1, 2)])
    def test_illa_sinr_eff_and_lowest_mcs_matches_sionna(
        self, device, mcs_category, mcs_table_index
    ):
        rs_phy = PHYAbstraction(device=device)
        ref_phy = RefPHYAbstraction(precision="single", device=device)

        rs_illa = InnerLoopLinkAdaptation(rs_phy, bler_target=0.05, device=device)
        ref_illa = RefILLA(ref_phy, bler_target=0.05, precision="single", device=device)

        sinr_eff = torch.tensor(
            [[0.01, 0.5, 2.0, 10.0, 100.0, 500.0]], dtype=torch.float32, device=device
        )
        num_re = torch.tensor(
            [[100, 200, 0, 300, 500, 1000]], dtype=torch.int32, device=device
        )

        rs_mcs, rs_low = rs_illa(
            sinr_eff=sinr_eff,
            num_allocated_re=num_re,
            mcs_table_index=mcs_table_index,
            mcs_category=mcs_category,
            return_lowest_available_mcs=True,
        )
        ref_mcs, ref_low = ref_illa(
            sinr_eff=sinr_eff,
            num_allocated_re=num_re,
            mcs_table_index=mcs_table_index,
            mcs_category=mcs_category,
            return_lowest_available_mcs=True,
        )

        torch.testing.assert_close(rs_mcs.to(torch.int32), ref_mcs.to(torch.int32))
        torch.testing.assert_close(rs_low.to(torch.int32), ref_low.to(torch.int32))

    @pytest.mark.parametrize("bler_target", [0.0, 1.0, -0.1, 1.1])
    def test_illa_bler_target_validation(self, bler_target):
        phy = PHYAbstraction(device="cpu")
        with pytest.raises(ValueError, match="bler_target"):
            InnerLoopLinkAdaptation(phy, bler_target=bler_target, device="cpu")
        illa = InnerLoopLinkAdaptation(phy, bler_target=0.1, device="cpu")
        with pytest.raises(ValueError, match="bler_target"):
            illa.bler_target = bler_target

    def test_illa_input_validation(self):
        phy = PHYAbstraction(device="cpu")
        illa = InnerLoopLinkAdaptation(phy, device="cpu")
        with pytest.raises(ValueError, match="Exactly one"):
            illa()

    @pytest.mark.parametrize("device", DEVICES)
    def test_illa_compiled(self, device):
        phy = PHYAbstraction(device=device)
        illa = InnerLoopLinkAdaptation(phy, device=device)
        compiled = torch.compile(illa)
        sinr = torch.rand(2, 4, 12, 4, 2, device=device) * 50.0
        actual = compiled(sinr)
        expected = illa(sinr)
        torch.testing.assert_close(actual, expected)


class TestOuterLoopLinkAdaptation:
    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("dtype,precision", DTYPES)
    def test_olla_multislot_and_reset_match_sionna(self, device, dtype, precision):
        rs_phy = PHYAbstraction(dtype=dtype, device=device)
        ref_phy = RefPHYAbstraction(precision=precision, device=device)

        num_ut = 6
        batch_size = 3
        rs_olla = OuterLoopLinkAdaptation(
            rs_phy,
            num_ut=num_ut,
            bler_target=0.1,
            delta_up=1.5,
            batch_size=batch_size,
            sinr_eff_init=2.0,
            sinr_eff_init_fill=0.5,
            offset_min=-5.0,
            offset_max=5.0,
            dtype=dtype,
            device=device,
        )
        ref_olla = RefOLLA(
            ref_phy,
            num_ut=num_ut,
            bler_target=0.1,
            delta_up=1.5,
            batch_size=batch_size,
            sinr_eff_init=2.0,
            sinr_eff_init_fill=0.5,
            offset_min=-5.0,
            offset_max=5.0,
            precision=precision,
            device=device,
        )

        assert rs_olla.delta_down == pytest.approx(ref_olla.delta_down)
        torch.testing.assert_close(rs_olla.offset, ref_olla.offset)
        torch.testing.assert_close(rs_olla.sinr_eff_db_last, ref_olla.sinr_eff_db_last)

        gen = torch.Generator(device="cpu").manual_seed(2026)
        for slot in range(15):
            num_re = torch.randint(0, 400, (batch_size, num_ut), dtype=torch.int32, generator=gen).to(device)
            harq = torch.randint(-1, 2, (batch_size, num_ut), dtype=torch.int32, generator=gen).to(device)
            sinr_eff = (torch.rand(batch_size, num_ut, dtype=dtype, generator=gen) * 30.0).to(device)
            # Inject missing SINR feedback (<= 0) in some slots
            if slot % 3 == 0:
                sinr_eff[:, 0] = 0.0

            rs_mcs = rs_olla(
                num_re,
                harq_feedback=harq if slot != 5 else None,
                sinr_eff=sinr_eff if slot != 7 else None,
                mcs_table_index=1,
                mcs_category=0,
            )
            ref_mcs = ref_olla(
                num_re,
                harq_feedback=harq if slot != 5 else None,
                sinr_eff=sinr_eff if slot != 7 else None,
                mcs_table_index=1,
                mcs_category=0,
            )

            torch.testing.assert_close(rs_mcs.to(torch.int32), ref_mcs.to(torch.int32))
            torch.testing.assert_close(rs_olla.offset, ref_olla.offset)
            torch.testing.assert_close(rs_olla.sinr_eff_db_last, ref_olla.sinr_eff_db_last)
            assert (rs_olla.offset >= rs_olla.offset_min).all()
            assert (rs_olla.offset <= rs_olla.offset_max).all()

        # Verify reset() with non-positive entries matches Sionna
        init_tensor = torch.tensor(
            [[0.0, -1.0, 1.0, 5.0, 10.0, 0.0]] * batch_size, dtype=dtype, device=device
        )
        rs_olla.reset(sinr_eff_init=init_tensor, sinr_eff_init_fill=0.25)
        ref_olla.reset(sinr_eff_init=init_tensor, sinr_eff_init_fill=0.25)

        torch.testing.assert_close(rs_olla.offset, ref_olla.offset)
        torch.testing.assert_close(rs_olla.sinr_eff_db_last, ref_olla.sinr_eff_db_last)
        assert torch.all(rs_olla.offset == 0.0)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("batch_size", [None, 2, [2, 3]])
    def test_olla_batch_shapes_match_sionna(self, device, batch_size):
        rs_phy = PHYAbstraction(device=device)
        ref_phy = RefPHYAbstraction(precision="single", device=device)

        num_ut = 4
        rs_olla = OuterLoopLinkAdaptation(rs_phy, num_ut=num_ut, batch_size=batch_size, device=device)
        ref_olla = RefOLLA(ref_phy, num_ut=num_ut, batch_size=batch_size, precision="single", device=device)

        shape = ([] if batch_size is None else ([batch_size] if isinstance(batch_size, int) else batch_size)) + [num_ut]
        gen = torch.Generator(device="cpu").manual_seed(11)
        num_re = torch.randint(50, 300, shape, dtype=torch.int32, generator=gen).to(device)
        harq = torch.randint(0, 2, shape, dtype=torch.int32, generator=gen).to(device)
        sinr_eff = (torch.rand(shape, generator=gen) * 20.0 + 0.5).to(device)

        rs_mcs = rs_olla(num_re, harq, sinr_eff)
        ref_mcs = ref_olla(num_re, harq, sinr_eff)
        torch.testing.assert_close(rs_mcs.to(torch.int32), ref_mcs.to(torch.int32))
        torch.testing.assert_close(rs_olla.offset, ref_olla.offset)

    def test_olla_properties_and_validation(self):
        phy = PHYAbstraction(device="cpu")

        for bad_target in (0.0, 1.0, -0.1, 1.1):
            with pytest.raises(ValueError, match="bler_target"):
                OuterLoopLinkAdaptation(phy, num_ut=2, bler_target=bad_target, device="cpu")
        with pytest.raises(ValueError, match="delta_up"):
            OuterLoopLinkAdaptation(phy, num_ut=2, delta_up=0.0, device="cpu")
        with pytest.raises(ValueError, match="sinr_eff_init_fill"):
            OuterLoopLinkAdaptation(phy, num_ut=2, sinr_eff_init_fill=0.0, device="cpu")
        with pytest.raises(ValueError, match="offset_min"):
            OuterLoopLinkAdaptation(phy, num_ut=2, offset_min=5.0, offset_max=0.0, device="cpu")

        olla = OuterLoopLinkAdaptation(phy, num_ut=2, bler_target=0.1, delta_up=1.0, device="cpu")
        olla.bler_target = 0.2
        assert olla.delta_down == pytest.approx(1.0 * 0.2 / 0.8)
        assert float(olla._illa.bler_target.item()) == pytest.approx(0.2)

        olla.delta_up = 2.0
        assert olla.delta_down == pytest.approx(2.0 * 0.2 / 0.8)

        olla.offset_min = -10.0
        olla.offset_max = 10.0
        assert olla.offset_min == -10.0
        assert olla.offset_max == 10.0

        with pytest.raises(ValueError, match="bler_target"):
            olla.bler_target = 1.0
        with pytest.raises(ValueError, match="delta_up"):
            olla.delta_up = -1.0
        with pytest.raises(ValueError, match="offset_min"):
            olla.offset_min = olla.offset_max + 1.0
        with pytest.raises(ValueError, match="offset_min"):
            olla.offset_max = olla.offset_min - 1.0

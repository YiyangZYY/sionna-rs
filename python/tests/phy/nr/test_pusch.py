"""Tests for `sionna_rs.phy.nr` (5G NR configs, TBEncoder/TBDecoder, LayerMapper, PUSCH)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from sionna_rs.phy.channel import OFDMChannel
from sionna_rs.phy.channel.tr38901 import AntennaArray, CDL, PanelArray
from sionna_rs.phy.nr import (
    CarrierConfig,
    LayerDemapper,
    LayerMapper,
    PUSCHConfig,
    PUSCHDMRSConfig,
    PUSCHLMMSEChannelEstimator,
    PUSCHLSChannelEstimator,
    PUSCHReceiver,
    PUSCHTransmitter,
    TBConfig,
    TBDecoder,
    TBEncoder,
    calculate_tb_size,
    decode_mcs_index,
)
from sionna_rs.links.coded_ofdm import ebno_db_to_no_ofdm

ROOT = Path(__file__).resolve().parents[4]
UNIT_FIXTURE = ROOT / "fixtures/phy/nr/pusch.npz"
BLER_FIXTURE = ROOT / "fixtures/phy/nr/pusch_cdl_bler.npz"

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module")
def unit_data():
    return np.load(UNIT_FIXTURE)


def test_decode_mcs_index(unit_data):
    idx_t1 = torch.arange(29, dtype=torch.int32)
    m1, r1 = decode_mcs_index(idx_t1, table_index=1, is_pusch=True, transform_precoding=False)
    np.testing.assert_array_equal(m1.numpy(), unit_data["mcs_t1_mod"])
    np.testing.assert_allclose(r1.numpy(), unit_data["mcs_t1_rate"], atol=1e-7)

    idx_t2 = torch.arange(28, dtype=torch.int32)
    m2, r2 = decode_mcs_index(idx_t2, table_index=2, is_pusch=True, transform_precoding=False)
    np.testing.assert_array_equal(m2.numpy(), unit_data["mcs_t2_mod"])
    np.testing.assert_allclose(r2.numpy(), unit_data["mcs_t2_rate"], atol=1e-7)

    m_f, r_f = decode_mcs_index(idx_t2, table_index=1, is_pusch=True, transform_precoding=True, pi2bpsk=False)
    np.testing.assert_array_equal(m_f.numpy(), unit_data["mcs_tp_f_mod"])
    np.testing.assert_allclose(r_f.numpy(), unit_data["mcs_tp_f_rate"], atol=1e-7)

    m_t, r_t = decode_mcs_index(idx_t2, table_index=1, is_pusch=True, transform_precoding=True, pi2bpsk=True)
    np.testing.assert_array_equal(m_t.numpy(), unit_data["mcs_tp_t_mod"])
    np.testing.assert_allclose(r_t.numpy(), unit_data["mcs_tp_t_rate"], atol=1e-7)


def test_calculate_tb_size(unit_data):
    tb_cases = [
        (4, 553 / 1024, 2784, 1),
        (4, 553 / 1024, 10000, 2),
        (6, 772 / 1024, 25000, 4),
    ]
    for i, (mod, rate, ncb, nl) in enumerate(tb_cases):
        tb_sz, cb_sz, n_cb, tb_crc, cb_crc, cw_len = calculate_tb_size(
            modulation_order=mod,
            target_coderate=rate,
            num_coded_bits=ncb,
            num_layers=nl,
            return_cw_length=True,
        )
        got = np.array([tb_sz.item(), cb_sz.item(), n_cb.item(), tb_crc.item(), cb_crc.item()], dtype=np.int32)
        np.testing.assert_array_equal(got, unit_data[f"tbs_{i}_vals"])
        np.testing.assert_array_equal(cw_len.numpy(), unit_data[f"tbs_{i}_cw_len"])


def test_pusch_config(unit_data):
    cfg_a = PUSCHConfig()
    np.testing.assert_array_equal(cfg_a.dmrs_mask, unit_data["cfg_a_dmrs_mask"])
    np.testing.assert_allclose(cfg_a.dmrs_grid, unit_data["cfg_a_dmrs_grid"], atol=1e-12)
    np.testing.assert_array_equal([cfg_a.tb_size, cfg_a.num_coded_bits], unit_data["cfg_a_meta"])

    cfg_b = PUSCHConfig(
        carrier_config=CarrierConfig(n_cell_id=17, subcarrier_spacing=30, n_size_grid=4, slot_number=3),
        pusch_dmrs_config=PUSCHDMRSConfig(
            config_type=2, length=2, additional_position=1,
            dmrs_port_set=[0, 2], n_id=(42, 99), n_scid=1, num_cdm_groups_without_data=2,
        ),
        tb_config=TBConfig(mcs_table=1, mcs_index=14),
        num_layers=2, num_antenna_ports=4, precoding="codebook", tpmi=15,
    )
    np.testing.assert_array_equal(cfg_b.dmrs_mask, unit_data["cfg_b_dmrs_mask"])
    np.testing.assert_allclose(cfg_b.dmrs_grid, unit_data["cfg_b_dmrs_grid"], atol=1e-12)
    np.testing.assert_allclose(cfg_b.dmrs_grid_precoded, unit_data["cfg_b_dmrs_grid_prec"], atol=1e-12)
    np.testing.assert_allclose(cfg_b.precoding_matrix, unit_data["cfg_b_w"], atol=1e-12)
    np.testing.assert_array_equal([cfg_b.tb_size, cfg_b.num_coded_bits], unit_data["cfg_b_meta"])

    cfg_c = PUSCHConfig(
        carrier_config=CarrierConfig(n_size_grid=3),
        pusch_dmrs_config=PUSCHDMRSConfig(config_type=1, length=1, additional_position=2, num_cdm_groups_without_data=1),
        mapping_type="B", symbol_allocation=(2, 10),
    )
    np.testing.assert_array_equal(cfg_c.dmrs_mask, unit_data["cfg_c_dmrs_mask"])
    np.testing.assert_allclose(cfg_c.dmrs_grid, unit_data["cfg_c_dmrs_grid"], atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_layer_mapper_demapper(unit_data, device):
    lm1 = LayerMapper(num_layers=4)
    ld1 = LayerDemapper(lm1, num_bits_per_symbol=4)
    s1 = torch.tensor(unit_data["lm1_in"], device=device)
    np.testing.assert_allclose(lm1(s1).cpu().numpy(), unit_data["lm1_out"], atol=1e-12)
    ll1 = torch.tensor(unit_data["ld1_in"], device=device)
    np.testing.assert_allclose(ld1(ll1).cpu().numpy(), unit_data["ld1_out"], atol=1e-12)

    lm2 = LayerMapper(num_layers=6)
    ld2 = LayerDemapper(lm2, num_bits_per_symbol=2)
    s2_0 = torch.tensor(unit_data["lm2_in0"], device=device)
    s2_1 = torch.tensor(unit_data["lm2_in1"], device=device)
    np.testing.assert_allclose(lm2([s2_0, s2_1]).cpu().numpy(), unit_data["lm2_out"], atol=1e-12)
    ll2 = torch.tensor(unit_data["ld2_in"], device=device)
    d0, d1 = ld2(ll2)
    np.testing.assert_allclose(d0.cpu().numpy(), unit_data["ld2_out0"], atol=1e-12)
    np.testing.assert_allclose(d1.cpu().numpy(), unit_data["ld2_out1"], atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_tb_encoder_decoder(unit_data, device):
    tbe_s = TBEncoder(
        target_tb_size=1352, num_coded_bits=2784, target_coderate=553 / 1024,
        num_bits_per_symbol=4, num_layers=1, n_rnti=[1, 7], n_id=[1, 42], device=device,
    )
    tbd_s = TBDecoder(tbe_s, num_bp_iter=15, device=device)
    b_s = torch.tensor(unit_data["tbe_s_b"], device=device)
    c_s = tbe_s(b_s)
    np.testing.assert_array_equal(c_s.cpu().numpy(), unit_data["tbe_s_c"])
    bhat_s, crc_s = tbd_s(torch.tensor(unit_data["tbd_s_llr"], device=device))
    np.testing.assert_array_equal(bhat_s.cpu().numpy(), unit_data["tbd_s_bhat"])
    np.testing.assert_array_equal(crc_s.cpu().numpy(), unit_data["tbd_s_crc"])

    tbe_l = TBEncoder(
        target_tb_size=10248, num_coded_bits=20736, target_coderate=553 / 1024,
        num_bits_per_symbol=4, num_layers=2, n_rnti=123, n_id=77, device=device,
    )
    tbd_l = TBDecoder(tbe_l, num_bp_iter=15, device=device)
    b_l = torch.tensor(unit_data["tbe_l_b"], device=device)
    c_l = tbe_l(b_l)
    np.testing.assert_array_equal(c_l.cpu().numpy(), unit_data["tbe_l_c"])
    bhat_l, crc_l = tbd_l(torch.tensor(unit_data["tbd_l_llr"], device=device))
    np.testing.assert_array_equal(bhat_l.cpu().numpy(), unit_data["tbd_l_bhat"])
    np.testing.assert_array_equal(crc_l.cpu().numpy(), unit_data["tbd_l_crc"])


@pytest.mark.parametrize("device", DEVICES)
def test_pusch_channel_estimators(unit_data, device):
    cfg_b = PUSCHConfig(
        carrier_config=CarrierConfig(n_cell_id=17, subcarrier_spacing=30, n_size_grid=4, slot_number=3),
        pusch_dmrs_config=PUSCHDMRSConfig(
            config_type=2, length=2, additional_position=1,
            dmrs_port_set=[0, 2], n_id=(42, 99), n_scid=1, num_cdm_groups_without_data=2,
        ),
        tb_config=TBConfig(mcs_table=1, mcs_index=14),
        num_layers=2, num_antenna_ports=4, precoding="codebook", tpmi=15,
    )
    tx_b = PUSCHTransmitter(cfg_b, return_bits=False, output_domain="freq", precision="double", device=device)
    x_b = tx_b(torch.tensor(unit_data["ch_b_bits"], device=device))
    np.testing.assert_allclose(x_b.cpu().numpy(), unit_data["ch_b_x"], atol=1e-12)

    y_b = torch.tensor(unit_data["ch_b_y"], device=device)
    no_b = torch.tensor(0.25, dtype=torch.float64, device=device)

    ls_est = PUSCHLSChannelEstimator(
        tx_b.resource_grid, cfg_b.dmrs.length, cfg_b.dmrs.additional_position,
        cfg_b.dmrs.num_cdm_groups_without_data, interpolation_type="lin",
    )
    h_hat_ls, err_ls = ls_est(y_b, no_b)
    np.testing.assert_allclose(h_hat_ls.cpu().numpy(), unit_data["ch_b_hhat_ls"], atol=1e-12)
    np.testing.assert_allclose(
        err_ls.cpu().numpy(),
        np.broadcast_to(unit_data["ch_b_err_ls"], err_ls.shape),
        atol=1e-12,
    )

    cov_f = torch.tensor(unit_data["ch_b_cov_f"], device=device)
    cov_t = torch.tensor(unit_data["ch_b_cov_t"], device=device)
    lmmse_est = PUSCHLMMSEChannelEstimator(
        tx_b.resource_grid, cfg_b.dmrs.length, cfg_b.dmrs.additional_position,
        cfg_b.dmrs.num_cdm_groups_without_data, cov_t, cov_f, order="t-f",
    )
    h_hat_lm, err_lm = lmmse_est(y_b, no_b)
    np.testing.assert_allclose(h_hat_lm.cpu().numpy(), unit_data["ch_b_hhat_lmmse"], atol=1e-10)
    np.testing.assert_allclose(err_lm.cpu().numpy(), unit_data["ch_b_err_lmmse"], atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_pusch_tx_rx_freq_and_time(unit_data, device):
    pc0 = PUSCHConfig(
        carrier_config=CarrierConfig(n_size_grid=2, subcarrier_spacing=30),
        pusch_dmrs_config=PUSCHDMRSConfig(
            config_type=1, length=1, additional_position=1,
            dmrs_port_set=[0, 1], num_cdm_groups_without_data=2,
        ),
        tb_config=TBConfig(mcs_table=1, mcs_index=10),
        num_layers=2, num_antenna_ports=2, precoding="codebook", tpmi=1, n_rnti=10,
    )
    pc1 = pc0.clone()
    pc1.dmrs.dmrs_port_set = [2, 3]
    pc1.n_rnti = 20
    pc1.tpmi = 2

    tx_f = PUSCHTransmitter([pc0, pc1], return_bits=False, output_domain="freq", precision="double", device=device)
    rx_f_ls = PUSCHReceiver(tx_f, channel_estimator=None, return_tb_crc_status=True, precision="double", device=device)
    rx_f_pf = PUSCHReceiver(tx_f, channel_estimator="perfect", return_tb_crc_status=True, precision="double", device=device)

    x_f = tx_f(torch.tensor(unit_data["freq_b"], device=device))
    np.testing.assert_allclose(x_f.cpu().numpy(), unit_data["freq_x"], atol=1e-12)

    y_f = torch.tensor(unit_data["freq_y"], device=device)
    h_f = torch.tensor(unit_data["freq_h"], device=device)
    no_f = torch.tensor(0.03125, dtype=torch.float64, device=device)
    bhat_ls, crc_ls = rx_f_ls(y_f, no_f)
    bhat_pf, crc_pf = rx_f_pf(y_f, no_f, h_f)
    np.testing.assert_array_equal(bhat_ls.cpu().numpy(), unit_data["freq_bhat_ls"])
    np.testing.assert_array_equal(crc_ls.cpu().numpy(), unit_data["freq_crc_ls"])
    np.testing.assert_array_equal(bhat_pf.cpu().numpy(), unit_data["freq_bhat_pf"])
    np.testing.assert_array_equal(crc_pf.cpu().numpy(), unit_data["freq_crc_pf"])

    # Time domain
    pc_t = PUSCHConfig(
        carrier_config=CarrierConfig(n_size_grid=2, subcarrier_spacing=30),
        pusch_dmrs_config=PUSCHDMRSConfig(
            config_type=1, length=1, additional_position=1, num_cdm_groups_without_data=2
        ),
        tb_config=TBConfig(mcs_table=1, mcs_index=10),
        num_layers=1, num_antenna_ports=1, precoding="non-codebook",
    )
    tx_t = PUSCHTransmitter(pc_t, return_bits=False, output_domain="time", precision="double", device=device)
    rx_t = PUSCHReceiver(tx_t, channel_estimator=None, input_domain="time", l_min=0, return_tb_crc_status=True, precision="double", device=device)
    x_t = tx_t(torch.tensor(unit_data["time_b"], device=device))
    np.testing.assert_allclose(x_t.cpu().numpy(), unit_data["time_x"], atol=1e-12)
    bhat_t, crc_t = rx_t(torch.tensor(unit_data["time_y"], device=device), torch.tensor(0.03125, dtype=torch.float64, device=device))
    np.testing.assert_array_equal(bhat_t.cpu().numpy(), unit_data["time_bhat"])
    np.testing.assert_array_equal(crc_t.cpu().numpy(), unit_data["time_crc"])


@pytest.mark.parametrize("device", DEVICES)
def test_pusch_cdl_bler(device):
    ref = np.load(BLER_FIXTURE)
    ebno_dbs = ref["ebno_dbs"]
    ref_blers = ref["blers"]
    ref_n = int(ref["num_blocks"])

    torch.manual_seed(777)
    pc = PUSCHConfig(
        carrier_config=CarrierConfig(subcarrier_spacing=30, n_size_grid=4),
        pusch_dmrs_config=PUSCHDMRSConfig(
            config_type=1, length=1, additional_position=1, num_cdm_groups_without_data=2
        ),
        tb_config=TBConfig(mcs_table=1, mcs_index=14),
        num_layers=2,
        num_antenna_ports=2,
        precoding="codebook",
        tpmi=1,
    )
    tx = PUSCHTransmitter(pc, return_bits=True, output_domain="freq", precision="single", device=device)
    rx = PUSCHReceiver(tx, channel_estimator=None, return_tb_crc_status=True, precision="single", device=device)

    ut_array = AntennaArray(
        num_rows=1, num_cols=1, polarization="dual", polarization_type="cross",
        antenna_pattern="omni", carrier_frequency=3.5e9, device=device,
    )
    bs_array = PanelArray(
        num_rows_per_panel=1, num_cols_per_panel=2, polarization="dual", polarization_type="VH",
        antenna_pattern="38.901", carrier_frequency=3.5e9, device=device,
    )
    cdl = CDL(
        "A", delay_spread=100e-9, carrier_frequency=3.5e9,
        ut_array=ut_array, bs_array=bs_array, direction="uplink",
        min_speed=10.0, device=device,
    )
    ofdm_ch = OFDMChannel(cdl, tx.resource_grid, normalize_channel=True, return_channel=False)

    batch_size = 100 if device == "cpu" else 200
    num_batches = 8 if device == "cpu" else 10
    n_blocks = batch_size * num_batches

    with torch.no_grad():
        for ebno_db, ref_bler in zip(ebno_dbs, ref_blers):
            no = ebno_db_to_no_ofdm(
                float(ebno_db),
                pc.tb.num_bits_per_symbol,
                pc.tb.target_coderate,
                tx.resource_grid,
            )
            block_errors = 0
            for _ in range(num_batches):
                x, b = tx(batch_size)
                y = ofdm_ch(x, no)
                b_hat, _ = rx(y, no)
                block_errors += int((b != b_hat).any(dim=-1).sum().item())
            bler = block_errors / n_blocks
            p_pool = max(0.01, min(0.99, 0.5 * (bler + ref_bler)))
            se = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_blocks + 1.0 / ref_n))
            assert abs(bler - ref_bler) <= 4.0 * se + 0.015, (
                f"Eb/N0={ebno_db} dB ({device}): got BLER={bler:.4f}, ref={ref_bler:.4f} (4*SE={4*se:.4f})"
            )

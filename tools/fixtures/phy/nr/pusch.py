"""Generate Sionna 2.2.1 reference fixtures for `phy/nr/` (PUSCH) and CDL BLER."""

from pathlib import Path
import sys

import numpy as np
import torch

from sionna.phy.channel import OFDMChannel
from sionna.phy.channel.tr38901 import AntennaArray, CDL, PanelArray
from sionna.phy.nr import (
    CarrierConfig,
    LayerDemapper,
    LayerMapper,
    PUSCHConfig,
    PUSCHDMRSConfig,
    PUSCHLMMSEChannelEstimator,
    PUSCHLSChannelEstimator,
    PUSCHPilotPattern,
    PUSCHPrecoder,
    PUSCHReceiver,
    PUSCHTransmitter,
    TBConfig,
    TBDecoder,
    TBEncoder,
    calculate_tb_size,
    decode_mcs_index,
)
from sionna.phy.ofdm import tdl_freq_cov_mat, tdl_time_cov_mat

ROOT = Path(__file__).resolve().parents[4]
OUT_UNIT = ROOT / "fixtures/phy/nr/pusch.npz"
OUT_BLER = ROOT / "fixtures/phy/nr/pusch_cdl_bler.npz"


def generate_unit_fixture() -> None:
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    data: dict[str, np.ndarray] = {}

    # 1. decode_mcs_index
    idx_t1 = torch.arange(29, dtype=torch.int32)
    m1, r1 = decode_mcs_index(idx_t1, table_index=1, is_pusch=True, transform_precoding=False, device="cpu")
    idx_t2 = torch.arange(28, dtype=torch.int32)
    m2, r2 = decode_mcs_index(idx_t2, table_index=2, is_pusch=True, transform_precoding=False, device="cpu")
    m1_tp_f, r1_tp_f = decode_mcs_index(idx_t2, table_index=1, is_pusch=True, transform_precoding=True, pi2bpsk=False, device="cpu")
    m1_tp_t, r1_tp_t = decode_mcs_index(idx_t2, table_index=1, is_pusch=True, transform_precoding=True, pi2bpsk=True, device="cpu")
    data["mcs_t1_mod"] = m1.numpy()
    data["mcs_t1_rate"] = r1.numpy()
    data["mcs_t2_mod"] = m2.numpy()
    data["mcs_t2_rate"] = r2.numpy()
    data["mcs_tp_f_mod"] = m1_tp_f.numpy()
    data["mcs_tp_f_rate"] = r1_tp_f.numpy()
    data["mcs_tp_t_mod"] = m1_tp_t.numpy()
    data["mcs_tp_t_rate"] = r1_tp_t.numpy()

    # 2. calculate_tb_size (small, medium, multi-CB)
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
            device="cpu",
        )
        data[f"tbs_{i}_vals"] = np.array(
            [tb_sz.item(), cb_sz.item(), n_cb.item(), tb_crc.item(), cb_crc.item()], dtype=np.int32
        )
        data[f"tbs_{i}_cw_len"] = cw_len.numpy()

    # 3. PUSCHConfig (A: default, B: 2L/4P codebook + DMRS type 2 length 2, C: mapping B)
    cfg_a = PUSCHConfig()
    data["cfg_a_dmrs_mask"] = cfg_a.dmrs_mask
    data["cfg_a_dmrs_grid"] = cfg_a.dmrs_grid
    data["cfg_a_meta"] = np.array([cfg_a.tb_size, cfg_a.num_coded_bits], dtype=np.int32)

    cfg_b = PUSCHConfig(
        carrier_config=CarrierConfig(n_cell_id=17, subcarrier_spacing=30, n_size_grid=4, slot_number=3),
        pusch_dmrs_config=PUSCHDMRSConfig(
            config_type=2, length=2, additional_position=1,
            dmrs_port_set=[0, 2], n_id=(42, 99), n_scid=1, num_cdm_groups_without_data=2,
        ),
        tb_config=TBConfig(mcs_table=1, mcs_index=14),
        num_layers=2, num_antenna_ports=4, precoding="codebook", tpmi=15,
    )
    data["cfg_b_dmrs_mask"] = cfg_b.dmrs_mask
    data["cfg_b_dmrs_grid"] = cfg_b.dmrs_grid
    data["cfg_b_dmrs_grid_prec"] = cfg_b.dmrs_grid_precoded
    data["cfg_b_w"] = cfg_b.precoding_matrix
    data["cfg_b_meta"] = np.array([cfg_b.tb_size, cfg_b.num_coded_bits], dtype=np.int32)

    cfg_c = PUSCHConfig(
        carrier_config=CarrierConfig(n_size_grid=3),
        pusch_dmrs_config=PUSCHDMRSConfig(config_type=1, length=1, additional_position=2, num_cdm_groups_without_data=1),
        mapping_type="B", symbol_allocation=(2, 10),
    )
    data["cfg_c_dmrs_mask"] = cfg_c.dmrs_mask
    data["cfg_c_dmrs_grid"] = cfg_c.dmrs_grid

    # 4. LayerMapper / LayerDemapper (single CW and dual CW)
    lm1 = LayerMapper(num_layers=4, precision="double", device="cpu")
    ld1 = LayerDemapper(lm1, num_bits_per_symbol=4, precision="double", device="cpu")
    s1 = torch.tensor(rng.standard_normal((2, 48)) + 1j * rng.standard_normal((2, 48)), dtype=torch.complex128)
    m_s1 = lm1(s1)
    ll1 = torch.tensor(rng.standard_normal((2, 4, 48)), dtype=torch.float64)
    d_ll1 = ld1(ll1)
    data["lm1_in"] = s1.numpy()
    data["lm1_out"] = m_s1.numpy()
    data["ld1_in"] = ll1.numpy()
    data["ld1_out"] = d_ll1.numpy()

    lm2 = LayerMapper(num_layers=6, precision="double", device="cpu")
    ld2 = LayerDemapper(lm2, num_bits_per_symbol=2, precision="double", device="cpu")
    s2_0 = torch.tensor(rng.standard_normal((2, 30)) + 1j * rng.standard_normal((2, 30)), dtype=torch.complex128)
    s2_1 = torch.tensor(rng.standard_normal((2, 30)) + 1j * rng.standard_normal((2, 30)), dtype=torch.complex128)
    m_s2 = lm2([s2_0, s2_1])
    ll2 = torch.tensor(rng.standard_normal((2, 6, 20)), dtype=torch.float64)
    d_ll2_0, d_ll2_1 = ld2(ll2)
    data["lm2_in0"] = s2_0.numpy()
    data["lm2_in1"] = s2_1.numpy()
    data["lm2_out"] = m_s2.numpy()
    data["ld2_in"] = ll2.numpy()
    data["ld2_out0"] = d_ll2_0.numpy()
    data["ld2_out1"] = d_ll2_1.numpy()

    # 5. TBEncoder / TBDecoder (2-TX small TB and 1-TX multi-CB TB)
    tbe_s = TBEncoder(
        target_tb_size=1352, num_coded_bits=2784, target_coderate=553 / 1024,
        num_bits_per_symbol=4, num_layers=1, n_rnti=[1, 7], n_id=[1, 42],
        precision="double", device="cpu",
    )
    tbd_s = TBDecoder(tbe_s, num_bp_iter=15, precision="double", device="cpu")
    b_s = torch.tensor(rng.integers(0, 2, size=(2, 2, 1352)), dtype=torch.float64)
    c_s = tbe_s(b_s)
    llr_s = 6.0 * (2.0 * c_s - 1.0) + torch.tensor(rng.normal(0.0, 0.5, size=c_s.shape), dtype=torch.float64)
    bhat_s, crc_s = tbd_s(llr_s)
    data["tbe_s_b"] = b_s.numpy()
    data["tbe_s_c"] = c_s.numpy()
    data["tbd_s_llr"] = llr_s.numpy()
    data["tbd_s_bhat"] = bhat_s.numpy()
    data["tbd_s_crc"] = crc_s.numpy()

    tbe_l = TBEncoder(
        target_tb_size=10248, num_coded_bits=20736, target_coderate=553 / 1024,
        num_bits_per_symbol=4, num_layers=2, n_rnti=123, n_id=77,
        precision="double", device="cpu",
    )
    tbd_l = TBDecoder(tbe_l, num_bp_iter=15, precision="double", device="cpu")
    b_l = torch.tensor(rng.integers(0, 2, size=(1, 10248)), dtype=torch.float64)
    c_l = tbe_l(b_l)
    llr_l = 6.0 * (2.0 * c_l - 1.0) + torch.tensor(rng.normal(0.0, 0.5, size=c_l.shape), dtype=torch.float64)
    bhat_l, crc_l = tbd_l(llr_l)
    data["tbe_l_b"] = b_l.numpy()
    data["tbe_l_c"] = c_l.numpy()
    data["tbd_l_llr"] = llr_l.numpy()
    data["tbd_l_bhat"] = bhat_l.numpy()
    data["tbd_l_crc"] = crc_l.numpy()

    # 6. PUSCHPrecoder + PUSCHLSChannelEstimator + PUSCHLMMSEChannelEstimator
    tx_b = PUSCHTransmitter(cfg_b, return_bits=False, output_domain="freq", precision="double", device="cpu")
    b_b = torch.tensor(rng.integers(0, 2, size=(2, 1, cfg_b.tb_size)), dtype=torch.float64)
    x_b = tx_b(b_b)
    # Channel: [B=2, rx=1, rx_ant=4, tx=1, tx_ant=4, S=14, F=48]
    h_b = torch.tensor(
        (rng.standard_normal((2, 1, 4, 1, 4, 14, 48)) + 1j * rng.standard_normal((2, 1, 4, 1, 4, 14, 48))) / np.sqrt(2.0),
        dtype=torch.complex128,
    )
    # y = sum_{tx, tx_ant} h * x + noise
    y_b = torch.einsum("bratsf,btsf->brasf", h_b.reshape(2, 1, 4, 4, 14, 48), x_b.reshape(2, 4, 14, 48))
    noise_b = torch.tensor(
        (rng.standard_normal(y_b.shape) + 1j * rng.standard_normal(y_b.shape)) * np.sqrt(0.125),
        dtype=torch.complex128,
    )
    y_b = y_b + noise_b
    no_b = torch.tensor(0.25, dtype=torch.float64)

    ls_est_b = PUSCHLSChannelEstimator(
        tx_b.resource_grid, cfg_b.dmrs.length, cfg_b.dmrs.additional_position,
        cfg_b.dmrs.num_cdm_groups_without_data, interpolation_type="lin",
        precision="double", device="cpu",
    )
    h_hat_ls_b, err_ls_b = ls_est_b(y_b, no_b)

    cov_f = tdl_freq_cov_mat("A", cfg_b.carrier.subcarrier_spacing * 1e3, cfg_b.num_subcarriers, 100e-9, precision="double", device="cpu")
    cov_t = tdl_time_cov_mat("A", 5.0, 3.5e9, tx_b.resource_grid.ofdm_symbol_duration, cfg_b.l_d, precision="double", device="cpu")
    lmmse_est_b = PUSCHLMMSEChannelEstimator(
        tx_b.resource_grid, cfg_b.dmrs.length, cfg_b.dmrs.additional_position,
        cfg_b.dmrs.num_cdm_groups_without_data, cov_t, cov_f, order="t-f",
        precision="double", device="cpu",
    )
    h_hat_lmmse_b, err_lmmse_b = lmmse_est_b(y_b, no_b)

    data["ch_b_bits"] = b_b.numpy()
    data["ch_b_x"] = x_b.numpy()
    data["ch_b_h"] = h_b.numpy()
    data["ch_b_y"] = y_b.numpy()
    data["ch_b_hhat_ls"] = h_hat_ls_b.numpy()
    data["ch_b_err_ls"] = err_ls_b.numpy()
    data["ch_b_cov_f"] = cov_f.numpy()
    data["ch_b_cov_t"] = cov_t.numpy()
    data["ch_b_hhat_lmmse"] = h_hat_lmmse_b.numpy()
    data["ch_b_err_lmmse"] = err_lmmse_b.numpy()

    # 7. PUSCHTransmitter + PUSCHReceiver (2-TX, 2-layer codebook freq domain, perfect + LS)
    pc0 = PUSCHConfig(
        carrier_config=CarrierConfig(n_size_grid=2, subcarrier_spacing=30),
        pusch_dmrs_config=PUSCHDMRSConfig(config_type=1, length=1, additional_position=1, dmrs_port_set=[0, 1], num_cdm_groups_without_data=2),
        tb_config=TBConfig(mcs_table=1, mcs_index=10),
        num_layers=2, num_antenna_ports=2, precoding="codebook", tpmi=1, n_rnti=10,
    )
    pc1 = pc0.clone()
    pc1.dmrs.dmrs_port_set = [2, 3]
    pc1.n_rnti = 20
    pc1.tpmi = 2

    tx_f = PUSCHTransmitter([pc0, pc1], return_bits=False, output_domain="freq", precision="double", device="cpu")
    rx_f_ls = PUSCHReceiver(tx_f, channel_estimator=None, return_tb_crc_status=True, precision="double", device="cpu")
    rx_f_pf = PUSCHReceiver(tx_f, channel_estimator="perfect", return_tb_crc_status=True, precision="double", device="cpu")

    b_f = torch.tensor(rng.integers(0, 2, size=(2, 2, pc0.tb_size)), dtype=torch.float64)
    x_f = tx_f(b_f)
    # Use a gentle flat-ish channel so both LS and perfect CSI decode cleanly
    h_f_base = torch.tensor(
        (rng.standard_normal((2, 1, 4, 2, 2, 1, 1)) + 1j * rng.standard_normal((2, 1, 4, 2, 2, 1, 1))) / np.sqrt(2.0),
        dtype=torch.complex128,
    )
    h_f = h_f_base.expand(2, 1, 4, 2, 2, 14, 24).contiguous()
    y_f = torch.einsum("bratsf,btsf->brasf", h_f.reshape(2, 1, 4, 4, 14, 24), x_f.reshape(2, 4, 14, 24))
    y_f = y_f + torch.tensor(
        (rng.standard_normal(y_f.shape) + 1j * rng.standard_normal(y_f.shape)) * np.sqrt(0.015625),
        dtype=torch.complex128,
    )
    no_f = torch.tensor(0.03125, dtype=torch.float64)
    bhat_f_ls, crc_f_ls = rx_f_ls(y_f, no_f)
    bhat_f_pf, crc_f_pf = rx_f_pf(y_f, no_f, h_f)

    data["freq_b"] = b_f.numpy()
    data["freq_x"] = x_f.numpy()
    data["freq_h"] = h_f.numpy()
    data["freq_y"] = y_f.numpy()
    data["freq_bhat_ls"] = bhat_f_ls.numpy()
    data["freq_crc_ls"] = crc_f_ls.numpy()
    data["freq_bhat_pf"] = bhat_f_pf.numpy()
    data["freq_crc_pf"] = crc_f_pf.numpy()

    # 8. PUSCHTransmitter + PUSCHReceiver (time domain, 1-TX non-codebook)
    pc_t = PUSCHConfig(
        carrier_config=CarrierConfig(n_size_grid=2, subcarrier_spacing=30),
        pusch_dmrs_config=PUSCHDMRSConfig(config_type=1, length=1, additional_position=1, num_cdm_groups_without_data=2),
        tb_config=TBConfig(mcs_table=1, mcs_index=10),
        num_layers=1, num_antenna_ports=1, precoding="non-codebook",
    )
    tx_t = PUSCHTransmitter(pc_t, return_bits=False, output_domain="time", precision="double", device="cpu")
    rx_t_ls = PUSCHReceiver(tx_t, channel_estimator=None, input_domain="time", l_min=0, return_tb_crc_status=True, precision="double", device="cpu")
    b_t = torch.tensor(rng.integers(0, 2, size=(2, 1, pc_t.tb_size)), dtype=torch.float64)
    x_t = tx_t(b_t)
    # 1-tap ideal time channel + tiny noise
    y_t = x_t + torch.tensor(
        (rng.standard_normal(x_t.shape) + 1j * rng.standard_normal(x_t.shape)) * np.sqrt(0.015625),
        dtype=torch.complex128,
    )
    bhat_t, crc_t = rx_t_ls(y_t, torch.tensor(0.03125, dtype=torch.float64))
    data["time_b"] = b_t.numpy()
    data["time_x"] = x_t.numpy()
    data["time_y"] = y_t.numpy()
    data["time_bhat"] = bhat_t.numpy()
    data["time_crc"] = crc_t.numpy()

    OUT_UNIT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_UNIT, **data)
    size_kb = OUT_UNIT.stat().st_size / 1024.0
    print(f"Wrote {OUT_UNIT} ({size_kb:.1f} KiB)")


def generate_cdl_bler_fixture() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1234)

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
        antenna_pattern="omni", carrier_frequency=3.5e9, precision="single", device=device,
    )
    bs_array = PanelArray(
        num_rows_per_panel=1, num_cols_per_panel=2, polarization="dual", polarization_type="VH",
        antenna_pattern="38.901", carrier_frequency=3.5e9, precision="single", device=device,
    )
    cdl = CDL(
        "A", delay_spread=100e-9, carrier_frequency=3.5e9,
        ut_array=ut_array, bs_array=bs_array, direction="uplink",
        min_speed=10.0, precision="single", device=device,
    )
    ofdm_ch = OFDMChannel(cdl, tx.resource_grid, add_awgn=True, normalize_channel=True, return_channel=False, precision="single", device=device)

    ebno_dbs = np.array([1.0, 2.0, 4.0, 7.0], dtype=np.float64)
    batch_size = 200
    num_batches = 20
    n_blocks = batch_size * num_batches
    blers = np.zeros(len(ebno_dbs), dtype=np.float64)

    coderate = float(pc.tb.target_coderate)
    num_bits_per_symbol = int(pc.tb.num_bits_per_symbol)
    # Match Sionna's ebnodb2no with resource_grid (pilot overhead accounted for)
    from sionna.phy.utils import ebnodb2no

    with torch.no_grad():
        for i, ebno_db in enumerate(ebno_dbs):
            no = ebnodb2no(
                float(ebno_db),
                num_bits_per_symbol=num_bits_per_symbol,
                coderate=coderate,
                resource_grid=tx.resource_grid,
            )
            block_errors = 0
            for _ in range(num_batches):
                x, b = tx(batch_size)
                y = ofdm_ch(x, no)
                b_hat, _ = rx(y, no)
                err = (b != b_hat).any(dim=-1)
                block_errors += int(err.sum().item())
            blers[i] = block_errors / n_blocks
            print(f"Eb/N0 = {ebno_db:5.1f} dB -> BLER = {blers[i]:.4f} ({block_errors}/{n_blocks})")

    OUT_BLER.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_BLER,
        ebno_dbs=ebno_dbs,
        blers=blers,
        num_blocks=np.array(n_blocks, dtype=np.int64),
    )
    print(f"Wrote {OUT_BLER}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "unit"):
        generate_unit_fixture()
    if mode in ("all", "bler"):
        generate_cdl_bler_fixture()

"""Tests for `sionna_rs.links.PUSCHLink` (including CUDA-graph replay and CDL BLER)."""

from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import gpu

from sionna_rs.links import PUSCHLink
from sionna_rs.phy.channel.tr38901 import AntennaArray, CDL, PanelArray
from sionna_rs.phy.nr import CarrierConfig, PUSCHConfig, PUSCHDMRSConfig, TBConfig

ROOT = Path(__file__).resolve().parents[3]
BLER_FIXTURE = ROOT / "fixtures/phy/nr/pusch_cdl_bler.npz"
DEVICES = ["cpu", pytest.param("cuda", marks=gpu)]


def _make_pusch_link(device: str, *, use_cuda_graph: bool = True) -> PUSCHLink:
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
    return PUSCHLink(pc, cdl, perfect_csi=False, use_cuda_graph=use_cuda_graph, device=device)


@gpu
def test_pusch_graph_replay_preserves_previous_slot_outputs():
    link = _make_pusch_link("cuda")
    first = link(4, -5.0)
    saved = tuple(t.clone() for t in first)
    second = link(4, 20.0)
    assert not torch.equal(saved[0], second[0])  # fresh random payload
    for old, snapshot, new in zip(first, saved, second):
        assert old.data_ptr() != new.data_ptr()
        assert torch.equal(old, snapshot)


@pytest.mark.parametrize("device", DEVICES)
def test_pusch_link_cdl_bler(device):
    ref = np.load(BLER_FIXTURE)
    ebno_dbs = ref["ebno_dbs"]
    ref_blers = ref["blers"]
    ref_n = int(ref["num_blocks"])

    torch.manual_seed(999)
    link = _make_pusch_link(device, use_cuda_graph=True)

    batch_size = 100 if device == "cpu" else 200
    num_batches = 8 if device == "cpu" else 10
    n_blocks = batch_size * num_batches

    for ebno_db, ref_bler in zip(ebno_dbs, ref_blers):
        block_errors = 0
        for _ in range(num_batches):
            b, b_hat, _ = link(batch_size, float(ebno_db))
            block_errors += int((b != b_hat).any(dim=-1).sum().item())
        bler = block_errors / n_blocks
        p_pool = max(0.01, min(0.99, 0.5 * (bler + ref_bler)))
        se = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_blocks + 1.0 / ref_n))
        assert abs(bler - ref_bler) <= 4.0 * se + 0.015, (
            f"Eb/N0={ebno_db} dB ({device}): got BLER={bler:.4f}, ref={ref_bler:.4f} (4*SE={4*se:.4f})"
        )

"""Benchmark 5G NR PUSCH over 3GPP CDL-A (4-RX x 2-layer codebook) vs Sionna 2.2.1."""

import time

import numpy as np
import torch

from sionna_rs.links import PUSCHLink
from sionna_rs.phy.channel.tr38901 import AntennaArray, CDL, PanelArray
from sionna_rs.phy.nr import CarrierConfig, PUSCHConfig, PUSCHDMRSConfig, TBConfig


def bench_gpu(fn, warmup: int = 5, reps: int = 25) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


def main() -> None:
    from sionna.phy.channel import OFDMChannel as SionnaOFDMChannel
    from sionna.phy.channel.tr38901 import (
        AntennaArray as SionnaAntennaArray,
        CDL as SionnaCDL,
        PanelArray as SionnaPanelArray,
    )
    from sionna.phy.nr import (
        CarrierConfig as SionnaCarrierConfig,
        PUSCHConfig as SionnaPUSCHConfig,
        PUSCHDMRSConfig as SionnaPUSCHDMRSConfig,
        PUSCHReceiver as SionnaPUSCHReceiver,
        PUSCHTransmitter as SionnaPUSCHTransmitter,
        TBConfig as SionnaTBConfig,
    )
    from sionna.phy.utils import ebnodb2no

    assert torch.cuda.is_available(), "GPU required"
    dev = "cuda:0"
    print(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}\n")
    print(
        f"{'PRBs':<6}{'MCS':<5}{'batch':>6}"
        f"{'Sionna ms':>11}{'rs eager':>11}{'rs graph':>11}{'eager x':>10}{'graph x':>10}"
    )

    cases = [
        (4, 14, 16),
        (4, 14, 64),
        (4, 14, 256),
        (16, 14, 16),
        (16, 14, 64),
        (16, 14, 128),
    ]

    for n_prb, mcs, batch in cases:
        # sionna-rs (eager and CUDA-graph)
        pc_rs = PUSCHConfig(
            carrier_config=CarrierConfig(subcarrier_spacing=30, n_size_grid=n_prb),
            pusch_dmrs_config=PUSCHDMRSConfig(
                config_type=1, length=1, additional_position=1, num_cdm_groups_without_data=2
            ),
            tb_config=TBConfig(mcs_table=1, mcs_index=mcs),
            num_layers=2,
            num_antenna_ports=2,
            precoding="codebook",
            tpmi=1,
        )
        ut_rs = AntennaArray(
            num_rows=1, num_cols=1, polarization="dual", polarization_type="cross",
            antenna_pattern="omni", carrier_frequency=3.5e9, device=dev,
        )
        bs_rs = PanelArray(
            num_rows_per_panel=1, num_cols_per_panel=2, polarization="dual", polarization_type="VH",
            antenna_pattern="38.901", carrier_frequency=3.5e9, device=dev,
        )
        cdl_rs = CDL(
            "A", delay_spread=100e-9, carrier_frequency=3.5e9,
            ut_array=ut_rs, bs_array=bs_rs, direction="uplink", min_speed=10.0, device=dev,
        )
        link_eager = PUSCHLink(pc_rs, cdl_rs, use_cuda_graph=False, device=dev)
        link_graph = PUSCHLink(pc_rs, cdl_rs, use_cuda_graph=True, device=dev)

        t_eager = bench_gpu(lambda: link_eager(batch, ebno_db=4.0))
        t_graph = bench_gpu(lambda: link_graph(batch, ebno_db=4.0))

        # Sionna 2.2.1
        pc_s = SionnaPUSCHConfig(
            carrier_config=SionnaCarrierConfig(subcarrier_spacing=30, n_size_grid=n_prb),
            pusch_dmrs_config=SionnaPUSCHDMRSConfig(
                config_type=1, length=1, additional_position=1, num_cdm_groups_without_data=2
            ),
            tb_config=SionnaTBConfig(mcs_table=1, mcs_index=mcs),
            num_layers=2,
            num_antenna_ports=2,
            precoding="codebook",
            tpmi=1,
        )
        tx_s = SionnaPUSCHTransmitter(pc_s, return_bits=True, output_domain="freq", device=dev)
        rx_s = SionnaPUSCHReceiver(tx_s, return_tb_crc_status=True, device=dev)
        ut_s = SionnaAntennaArray(
            num_rows=1, num_cols=1, polarization="dual", polarization_type="cross",
            antenna_pattern="omni", carrier_frequency=3.5e9, device=dev,
        )
        bs_s = SionnaPanelArray(
            num_rows_per_panel=1, num_cols_per_panel=2, polarization="dual", polarization_type="VH",
            antenna_pattern="38.901", carrier_frequency=3.5e9, device=dev,
        )
        cdl_s = SionnaCDL(
            "A", delay_spread=100e-9, carrier_frequency=3.5e9,
            ut_array=ut_s, bs_array=bs_s, direction="uplink", min_speed=10.0, device=dev,
        )
        ch_s = SionnaOFDMChannel(cdl_s, tx_s.resource_grid, add_awgn=True, normalize_channel=True, device=dev)
        no_s = ebnodb2no(
            4.0,
            num_bits_per_symbol=int(pc_s.tb.num_bits_per_symbol),
            coderate=float(pc_s.tb.target_coderate),
            resource_grid=tx_s.resource_grid,
        )

        @torch.no_grad()
        def run_sionna():
            x, b = tx_s(batch)
            y = ch_s(x, no_s)
            return rx_s(y, no_s)

        t_s = bench_gpu(run_sionna)
        print(
            f"{n_prb:<6}{mcs:<5}{batch:>6}"
            f"{t_s:>11.2f}{t_eager:>11.2f}{t_graph:>11.2f}"
            f"{t_s / t_eager:>9.1f}x{t_s / t_graph:>9.1f}x"
        )


if __name__ == "__main__":
    main()

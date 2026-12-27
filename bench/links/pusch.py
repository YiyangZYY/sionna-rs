"""Benchmark 5G NR PUSCH over 3GPP CDL-A (4-RX x 2-layer codebook).

Compare steady-state wall time with Sionna's default eager receiver. Graph
capture is excluded. Use --json FILE to keep the latency samples.
"""

import argparse
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

import sionna_rs
from sionna_rs.links import PUSCHLink
from sionna_rs.links.coded_ofdm import ebno_db_to_no_ofdm
from sionna_rs.phy.channel.tr38901 import AntennaArray, CDL, PanelArray
from sionna_rs.phy.nr import CarrierConfig, PUSCHConfig, PUSCHDMRSConfig, TBConfig

WARMUP, REPS = 5, 25
SEED = 42
EBNO_DB = 4.0


def check_outputs(name, fn, batch, tb_size):
    """All paths must return independent slots, including after graph replay."""
    first = fn()
    snapshot = tuple(t.clone() for t in first)
    bits, decoded, crc = fn()
    if bits.shape != (batch, 1, tb_size) or decoded.shape != bits.shape or crc.shape != (batch, 1):
        raise ValueError(f"{name}: unexpected PUSCH output shapes {bits.shape}, {decoded.shape}, {crc.shape}")
    if (bits.dtype, decoded.dtype, crc.dtype) != (torch.float32, torch.float32, torch.bool):
        raise ValueError(f"{name}: expected single-precision bits and boolean CRC")
    if any(not torch.equal(a, b) for a, b in zip(first, snapshot, strict=True)):
        raise ValueError(f"{name}: replay overwrote a previous slot")
    if torch.equal(bits, snapshot[0]):
        raise ValueError(f"{name}: repeated the same transport bits")


def bench_gpu(paths, batch, tb_size):
    for name, fn in paths.items():
        check_outputs(name, fn, batch, tb_size)
        for _ in range(WARMUP):
            fn()
    torch.cuda.synchronize()
    # Rotate the first path so a single path doesn't always run on a colder GPU.
    order = list(paths)
    samples = {name: [] for name in paths}
    for _ in range(REPS):
        for name in order:
            t0 = time.perf_counter()
            paths[name]()
            torch.cuda.synchronize()
            samples[name].append((time.perf_counter() - t0) * 1e3)
        order.append(order.pop(0))
    return {
        name: dict(samples_ms=times, median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)))
        for name, times in samples.items()
    }


def revision():
    try:
        return subprocess.check_output(
            ["git", "describe", "--always", "--dirty", "--abbrev=12"],
            cwd=Path(__file__).parent, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="write timing samples and environment to this file")
    parser.add_argument("--quick", action="store_true", help="run only the smallest case")
    args = parser.parse_args()

    import sionna
    from sionna.phy import config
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

    if not torch.cuda.is_available() or not sionna_rs._native.HAS_CUDA:
        parser.error("a GPU and a CUDA build of sionna-rs are required")
    dev = "cuda:0"
    report = dict(
        revision=revision(), gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
        cuda=torch.version.cuda, sionna=sionna.__version__, sionna_rs=sionna_rs.__version__,
        warmup=WARMUP, reps=REPS, seed=SEED, ebno_db=EBNO_DB,
        baseline="sionna_eager", timing="steady-state synchronized wall time", cases=[],
    )
    print(f"GPU: {report['gpu']}, torch {torch.__version__}, sionna-rs {sionna_rs.__version__}")
    print(f"Median ms vs Sionna {sionna.__version__} eager (steady state, graph capture excluded)\n")
    print(
        f"{'PRBs':<6}{'MCS':<5}{'batch':>6}"
        f"{'Sionna':>11}{'rs eager':>11}{'rs graph':>11}{'eager x':>10}{'graph x':>10}"
    )

    cases = [
        (4, 14, 16),
        (4, 14, 64),
        (4, 14, 256),
        (16, 14, 16),
        (16, 14, 64),
        (16, 14, 128),
    ]

    if args.quick:
        cases = cases[:1]
    for n_prb, mcs, batch in cases:
        config.seed = SEED
        torch.manual_seed(SEED)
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
            EBNO_DB,
            num_bits_per_symbol=int(pc_s.tb.num_bits_per_symbol),
            coderate=float(pc_s.tb.target_coderate),
            resource_grid=tx_s.resource_grid,
            device=dev,
        )
        if (pc_s.tb_size, pc_s.num_coded_bits) != (pc_rs.tb_size, pc_rs.num_coded_bits):
            raise ValueError("PUSCH transport block or coded lengths differ")
        no_rs = ebno_db_to_no_ofdm(
            EBNO_DB, pc_rs.tb.num_bits_per_symbol, pc_rs.tb.target_coderate, link_eager.resource_grid
        )
        torch.testing.assert_close(no_s.item(), no_rs, rtol=1e-6, atol=0)

        @torch.no_grad()
        def run_sionna():
            x, b = tx_s(batch)
            y = ch_s(x, no_s)
            b_hat, crc = rx_s(y, no_s)
            return b, b_hat, crc

        times = bench_gpu({
            "sionna_eager": run_sionna,
            "rs_eager": lambda: link_eager(batch, ebno_db=EBNO_DB),
            "rs_graph": lambda: link_graph(batch, ebno_db=EBNO_DB),
        }, batch, pc_rs.tb_size)
        report["cases"].append(dict(
            prbs=n_prb, mcs=mcs, batch=batch, tb_size=pc_rs.tb_size, coded_bits=pc_rs.num_coded_bits,
            noise_variance=no_s.item(), times=times,
        ))
        t_s = times["sionna_eager"]["median_ms"]
        t_eager = times["rs_eager"]["median_ms"]
        t_graph = times["rs_graph"]["median_ms"]
        print(
            f"{n_prb:<6}{mcs:<5}{batch:>6}"
            f"{t_s:>11.2f}{t_eager:>11.2f}{t_graph:>11.2f}"
            f"{t_s / t_eager:>9.1f}x{t_s / t_graph:>9.1f}x"
        )
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Generate Sionna 2.2.1 golden test vectors for `sionna_rs.sys`.

Writes `fixtures/sys/core.npz` (deterministic outputs for EESM, ILLA, OLLA,
PHYAbstraction BLER/sinr_eff, PFSchedulerSUMIMO, Open-Loop UL PC, and Fair DL PC).

    python tools/fixtures/sys/core.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import sionna
import sionna.sys as nv_sys
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "fixtures" / "sys" / "core.npz"


def main() -> None:
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    dev = "cpu"

    # 1. EESM
    sinr_eesm = torch.from_numpy(
        (rng.uniform(0.2, 25.0, size=(4, 14, 24, 3, 1))).astype(np.float32)
    )
    mcs_eesm = torch.from_numpy(rng.integers(0, 28, size=(4, 3), dtype=np.int32))
    eesm = nv_sys.EESM(device=dev)
    eesm_out = eesm(sinr_eesm, mcs_eesm).cpu().numpy()

    # 2. Inner-Loop Link Adaptation
    sinr_illa = torch.from_numpy(rng.uniform(0.2, 40.0, size=(8, 6)).astype(np.float32))
    n_re_illa = torch.full((8, 6), 168, dtype=torch.int32)
    phy_abs = nv_sys.PHYAbstraction(device=dev)
    illa = nv_sys.InnerLoopLinkAdaptation(phy_abstraction=phy_abs, device=dev)
    illa_mcs = illa(sinr_eff=sinr_illa, num_allocated_re=n_re_illa).cpu().numpy()

    # 3. Outer-Loop Link Adaptation (2 steps to verify offset update)
    olla = nv_sys.OuterLoopLinkAdaptation(
        phy_abstraction=phy_abs, num_ut=6, batch_size=[4], device=dev
    )
    sinr_olla_1 = torch.from_numpy(rng.uniform(0.5, 25.0, size=(4, 6)).astype(np.float32))
    sinr_olla_2 = torch.from_numpy(rng.uniform(0.5, 25.0, size=(4, 6)).astype(np.float32))
    n_re_olla = torch.full((4, 6), 168, dtype=torch.int32)
    harq_olla_1 = torch.from_numpy(rng.integers(0, 2, size=(4, 6), dtype=np.int32))
    harq_olla_2 = torch.from_numpy(rng.integers(0, 2, size=(4, 6), dtype=np.int32))
    olla_mcs_1 = (
        olla(num_allocated_re=n_re_olla, sinr_eff=sinr_olla_1, harq_feedback=harq_olla_1)
        .cpu()
        .numpy()
    )
    olla_mcs_2 = (
        olla(num_allocated_re=n_re_olla, sinr_eff=sinr_olla_2, harq_feedback=harq_olla_2)
        .cpu()
        .numpy()
    )

    # 4. PHYAbstraction deterministic outputs (sinr_eff, bler, tbler)
    mcs_phy = torch.from_numpy(rng.integers(0, 28, size=(4, 3), dtype=np.int32))
    sinr_phy = torch.from_numpy(
        rng.uniform(0.2, 25.0, size=(4, 14, 16, 3, 1)).astype(np.float32)
    )
    _num_bits, _harq, phy_sinr_eff, phy_bler, phy_tbler = phy_abs(mcs_phy, sinr=sinr_phy)

    # 5. PFSchedulerSUMIMO
    sched = nv_sys.PFSchedulerSUMIMO(
        num_ut=6, num_freq_res=12, num_ofdm_sym=7, batch_size=[4], device=dev
    )
    rate_last = torch.from_numpy(rng.uniform(1.0, 50.0, size=(4, 6)).astype(np.float32))
    rate_ach = torch.from_numpy(
        rng.uniform(0.1, 10.0, size=(4, 7, 12, 6)).astype(np.float32)
    )
    sched_out = sched(rate_last, rate_ach).cpu().numpy()

    # 6. Open-loop UL power control
    pl_ul = torch.from_numpy(
        (10.0 ** rng.uniform(-12.0, -7.0, size=(8, 6))).astype(np.float32)
    )
    n_rb_ul = torch.from_numpy(rng.integers(1, 52, size=(8, 6), dtype=np.int32))
    tx_pow_ul = nv_sys.open_loop_uplink_power_control(pl_ul, n_rb_ul).cpu().numpy()

    # 7. Downlink fair power control
    pl_dl = torch.from_numpy(
        (10.0 ** rng.uniform(-11.0, -7.5, size=(4, 6))).astype(np.float32)
    )
    interf_dl = torch.full((4, 6), 1e-11, dtype=torch.float32)
    n_re_dl = torch.full((4, 6), 168, dtype=torch.int32)
    tx_pow_dl, util_dl = nv_sys.downlink_fair_power_control(
        pl_dl, interf_dl, n_re_dl, bs_max_power_dbm=40.0, fairness=1.0
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT,
        sionna_version=np.array(sionna.__version__),
        sinr_eesm=sinr_eesm.numpy(),
        mcs_eesm=mcs_eesm.numpy(),
        eesm_out=eesm_out,
        sinr_illa=sinr_illa.numpy(),
        n_re_illa=n_re_illa.numpy(),
        illa_mcs=illa_mcs,
        sinr_olla_1=sinr_olla_1.numpy(),
        sinr_olla_2=sinr_olla_2.numpy(),
        n_re_olla=n_re_olla.numpy(),
        harq_olla_1=harq_olla_1.numpy(),
        harq_olla_2=harq_olla_2.numpy(),
        olla_mcs_1=olla_mcs_1,
        olla_mcs_2=olla_mcs_2,
        mcs_phy=mcs_phy.numpy(),
        sinr_phy=sinr_phy.numpy(),
        phy_sinr_eff=phy_sinr_eff.cpu().numpy(),
        phy_bler=phy_bler.cpu().numpy(),
        phy_tbler=phy_tbler.cpu().numpy(),
        rate_last=rate_last.numpy(),
        rate_ach=rate_ach.numpy(),
        sched_out=sched_out,
        pl_ul=pl_ul.numpy(),
        n_rb_ul=n_rb_ul.numpy(),
        tx_pow_ul=tx_pow_ul,
        pl_dl=pl_dl.numpy(),
        interf_dl=interf_dl.numpy(),
        n_re_dl=n_re_dl.numpy(),
        tx_pow_dl=tx_pow_dl.cpu().numpy(),
        util_dl=util_dl.cpu().numpy(),
    )
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

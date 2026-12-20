"""System-level (SYS) core blocks in Sionna 2.2.1 and in sionna-rs, on the same GPU.

Times EESM effective SINR, Inner/Outer-Loop Link Adaptation, PHYAbstraction,
Proportional-Fair SU-MIMO scheduler, Open-Loop UL and Fair DL power control,
and HexGrid topology generation.

    python bench/sys/core.py
"""

from __future__ import annotations

import time

import torch

import sionna_rs.sys as rs_sys

try:
    import sionna.sys as nv_sys

    HAS_SIONNA = True
except ImportError:
    nv_sys = None
    HAS_SIONNA = False


def time_ms(fn, reps: int, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / reps * 1e3


def run_case(name: str, ours_fn, theirs_fn, reps: int) -> None:
    ours = time_ms(ours_fn, reps)
    if theirs_fn is not None:
        theirs = time_ms(theirs_fn, reps)
        print(f"{name:<34}{theirs:>12.3f}{ours:>14.3f}{theirs / ours:>9.1f}x")
    else:
        print(f"{name:<34}{'n/a':>12}{ours:>14.3f}{'n/a':>10}")


def main() -> None:
    dev = torch.device("cuda:0")
    dev_nv = "cuda:0"
    print(f"{torch.cuda.get_device_name(dev)}, torch {torch.__version__}\n")
    print(f"{'case':<34}{'Sionna ms':>12}{'sionna-rs ms':>14}{'speed-up':>10}")

    # 1. EESM effective SINR: [batch, num_ofdm_sym, num_subcarriers, num_ut, num_streams]
    sinr_eesm = torch.rand(16, 14, 128, 8, 1, device=dev) * 20.0 + 0.1
    mcs_idx = torch.randint(0, 28, (16, 8), dtype=torch.int32, device=dev)
    eesm_rs = rs_sys.EESM(device=dev)
    eesm_nv = nv_sys.EESM(device=dev_nv) if HAS_SIONNA else None
    run_case(
        "EESM (16x14x128x8)",
        lambda: eesm_rs(sinr_eesm, mcs_idx),
        (lambda: eesm_nv(sinr_eesm, mcs_idx)) if eesm_nv else None,
        reps=200,
    )

    # 2. Inner-Loop & Outer-Loop Link Adaptation
    sinr_eff = torch.rand(128, 32, device=dev) * 30.0 + 0.1
    n_re_illa = torch.full((128, 32), 168, dtype=torch.int32, device=dev)
    illa_rs = rs_sys.InnerLoopLinkAdaptation(
        phy_abstraction=rs_sys.PHYAbstraction(device=dev), device=dev
    )
    illa_nv = (
        nv_sys.InnerLoopLinkAdaptation(
            phy_abstraction=nv_sys.PHYAbstraction(device=dev_nv), device=dev_nv
        )
        if HAS_SIONNA
        else None
    )
    run_case(
        "ILLA (128x32)",
        lambda: illa_rs(sinr_eff=sinr_eff, num_allocated_re=n_re_illa),
        (lambda: illa_nv(sinr_eff=sinr_eff, num_allocated_re=n_re_illa)) if illa_nv else None,
        reps=500,
    )

    olla_rs = rs_sys.OuterLoopLinkAdaptation(
        phy_abstraction=rs_sys.PHYAbstraction(device=dev),
        num_ut=32,
        batch_size=[64],
        device=dev,
    )
    olla_nv = (
        nv_sys.OuterLoopLinkAdaptation(
            phy_abstraction=nv_sys.PHYAbstraction(device=dev_nv),
            num_ut=32,
            batch_size=[64],
            device=dev_nv,
        )
        if HAS_SIONNA
        else None
    )
    sinr_olla = torch.rand(64, 32, device=dev) * 20.0 + 0.5
    harq = torch.randint(0, 2, (64, 32), dtype=torch.int32, device=dev)
    n_re = torch.full((64, 32), 168, dtype=torch.int32, device=dev)
    run_case(
        "OLLA (64x32)",
        lambda: olla_rs(num_allocated_re=n_re, sinr_eff=sinr_olla, harq_feedback=harq),
        (lambda: olla_nv(num_allocated_re=n_re, sinr_eff=sinr_olla, harq_feedback=harq))
        if olla_nv
        else None,
        reps=200,
    )

    # 3. PHYAbstraction: sinr [batch, num_ofdm_sym, num_subcarriers, num_ut, num_streams]
    phy_rs = rs_sys.PHYAbstraction(device=dev)
    phy_nv = nv_sys.PHYAbstraction(device=dev_nv) if HAS_SIONNA else None
    mcs_phy = torch.randint(0, 28, (16, 8), dtype=torch.int32, device=dev)
    sinr_phy = torch.rand(16, 14, 64, 8, 1, device=dev) * 20.0 + 0.1
    run_case(
        "PHYAbstraction (16x14x64x8)",
        lambda: phy_rs(mcs_phy, sinr=sinr_phy),
        (lambda: phy_nv(mcs_phy, sinr=sinr_phy)) if phy_nv else None,
        reps=100,
    )

    # 4. PF SU-MIMO Scheduler
    sched_rs = rs_sys.PFSchedulerSUMIMO(
        num_ut=16, num_freq_res=52, num_ofdm_sym=14, batch_size=[32], device=dev
    )
    sched_nv = (
        nv_sys.PFSchedulerSUMIMO(
            num_ut=16, num_freq_res=52, num_ofdm_sym=14, batch_size=[32], device=dev_nv
        )
        if HAS_SIONNA
        else None
    )
    rate_last = torch.rand(32, 16, device=dev) * 100.0 + 1.0
    rate_ach = torch.rand(32, 14, 52, 16, device=dev) * 5.0 + 0.1
    run_case(
        "PFSchedulerSUMIMO (32x14x52x16)",
        lambda: sched_rs(rate_last, rate_ach),
        (lambda: sched_nv(rate_last, rate_ach)) if sched_nv else None,
        reps=100,
    )

    # 5. Open-loop UL power control
    pl_ul = torch.rand(64, 32, device=dev) * 1e-8 + 1e-12
    n_rb = torch.randint(1, 52, (64, 32), dtype=torch.int32, device=dev)
    run_case(
        "Open-Loop UL PC (64x32)",
        lambda: rs_sys.open_loop_uplink_power_control(pl_ul, n_rb),
        (lambda: nv_sys.open_loop_uplink_power_control(pl_ul, n_rb)) if HAS_SIONNA else None,
        reps=500,
    )

    # 6. Fair DL power control
    pl_dl = torch.rand(32, 16, device=dev) * 1e-8 + 1e-12
    interf = torch.full((32, 16), 1e-11, device=dev)
    n_re_dl = torch.full((32, 16), 168, dtype=torch.int32, device=dev)
    run_case(
        "Downlink Fair PC (32x16)",
        lambda: rs_sys.downlink_fair_power_control(
            pl_dl, interf, n_re_dl, bs_max_power_dbm=40.0, fairness=1.0
        ),
        (
            lambda: nv_sys.downlink_fair_power_control(
                pl_dl, interf, n_re_dl, bs_max_power_dbm=40.0, fairness=1.0
            )
        )
        if HAS_SIONNA
        else None,
        reps=200,
    )

    # 7. HexGrid topology
    run_case(
        "HexGrid topology (batch=16, 1-ring)",
        lambda: rs_sys.gen_hexgrid_topology(
            batch_size=16, num_rings=1, num_ut_per_sector=5, scenario="umi", device=dev
        ),
        (
            lambda: nv_sys.gen_hexgrid_topology(
                batch_size=16, num_rings=1, num_ut_per_sector=5, scenario="umi", device=dev_nv
            )
        )
        if HAS_SIONNA
        else None,
        reps=30,
    )

    # 8. Macro-fused 50-slot SYS simulation (batch=8, 6 UTs, 14x12 REs)
    b_sim, t_sim, s_sim, f_sim, u_sim = 8, 50, 14, 12, 6
    pl_sim = 10.0 ** (-8.5 - 1.5 * torch.rand(b_sim, t_sim, u_sim, device=dev))
    if_sim = torch.full((b_sim, t_sim, u_sim), 1e-11, device=dev)
    ra_sim = torch.rand(b_sim, t_sim, s_sim, f_sim, u_sim, device=dev) * 4.0 + 0.5
    phy_sim_rs = rs_sys.PHYAbstraction(device="cpu")

    def _nv_50_slots():
        phy_nv_s = nv_sys.PHYAbstraction(device=dev_nv)
        sched_nv_s = nv_sys.PFSchedulerSUMIMO(
            num_ut=u_sim, num_freq_res=f_sim, num_ofdm_sym=s_sim, batch_size=[b_sim], device=dev_nv
        )
        olla_nv_s = nv_sys.OuterLoopLinkAdaptation(
            phy_abstraction=phy_nv_s, num_ut=u_sim, batch_size=[b_sim], device=dev_nv
        )
        rate_l = torch.zeros(b_sim, u_sim, device=dev)
        harq_prev = torch.full((b_sim, u_sim), -1, dtype=torch.int32, device=dev)
        sinr_prev = torch.zeros(b_sim, u_sim, device=dev)
        for t in range(t_sim):
            sched_mask = sched_nv_s(rate_l, ra_sim[:, t])
            n_re_t = sched_mask.sum(dim=(1, 2, 4)).to(torch.int32)
            p_t, _ = nv_sys.downlink_fair_power_control(
                pl_sim[:, t], if_sim[:, t], n_re_t, bs_max_power_dbm=40.0, fairness=1.0
            )
            sinr_t = (p_t / n_re_t.clamp_min(1).float()) / (pl_sim[:, t] * if_sim[:, t])
            mcs_t = olla_nv_s(
                num_allocated_re=n_re_t,
                sinr_eff=sinr_t if t == 0 else sinr_prev,
                harq_feedback=harq_prev,
            )
            bits_t, harq_t, _, _, _ = phy_nv_s(
                mcs_t, sinr_eff=sinr_t, num_allocated_re=n_re_t
            )
            rate_l = bits_t.float()
            harq_prev = harq_t
            sinr_prev = sinr_t
        return rate_l

    run_case(
        "Fused 50-slot SYS sim (8x50x6)",
        lambda: rs_sys.simulate_slots(
            pl_sim, if_sim, ra_sim, phy_abstraction=phy_sim_rs, bs_max_power_dbm=40.0, fairness=1.0
        ),
        _nv_50_slots if HAS_SIONNA else None,
        reps=3,
    )


if __name__ == "__main__":
    main()

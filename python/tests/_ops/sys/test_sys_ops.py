"""Contract tests for all 7 SYS Rust+CUDA custom ops (`sionna_rs._ops.sys.*`).

Verifies:
- CPU vs CUDA parity on identical inputs (including non-multiple-of-64 batch sizes);
- `runs()` predicates for float32/float64 on CPU and CUDA;
- CUDA Graph capture and replay without stream synchronization or allocation errors.
"""

import pytest
import torch

from sionna_rs import _native
from sionna_rs._ops.sys import (
    effective_sinr,
    link_adaptation,
    metrics,
    phy_abstraction,
    power_control,
    scheduling,
    topology,
)

HAS_GPU = torch.cuda.is_available() and _native.HAS_CUDA
gpu_only = pytest.mark.skipif(not HAS_GPU, reason="CUDA GPU and cuda-enabled build required")


def _capture_and_replay(fn):
    """Warm up `fn`, capture it into a CUDA graph, replay it, and compare outputs."""
    # Warm up on a non-default stream (required by PyTorch CUDA graph capture).
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        expected = fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    g.replay()
    torch.cuda.synchronize()
    return expected, out


# ---------------------------------------------------------------------------
# 1. runs() predicates


def test_runs_predicates():
    f32 = torch.ones(4, dtype=torch.float32)
    f64 = torch.ones(4, dtype=torch.float64)
    i32 = torch.ones(4, dtype=torch.int32)

    assert scheduling.runs(f32, f32, f32)
    assert scheduling.runs(f64, f64, f64)
    assert not scheduling.runs(f32, f64, f32)

    assert effective_sinr.runs(f32, f32)
    assert effective_sinr.runs(f64, f64)

    assert power_control.runs(f32)
    assert power_control.runs(f64)
    assert not power_control.runs(i32)

    assert link_adaptation.runs(f32)
    assert link_adaptation.runs(f64)

    tbl_f32 = torch.ones(2, 2, 4, 3, 5, dtype=torch.float32)
    tbl_f64 = torch.ones(2, 2, 4, 3, 5, dtype=torch.float64)
    assert phy_abstraction.runs(f32, tbl_f32)
    assert phy_abstraction.runs(f64, tbl_f64)

    assert metrics.runs(f32)
    assert metrics.runs(f64)

    xy_f32 = torch.ones(4, 2, dtype=torch.float32)
    xy_f64 = torch.ones(4, 2, dtype=torch.float64)
    mir_f32 = torch.zeros(7, 2, dtype=torch.float32)
    mir_f64 = torch.zeros(7, 2, dtype=torch.float64)
    assert topology.runs(xy_f32, xy_f32, mir_f32)
    assert topology.runs(xy_f64, xy_f64, mir_f64)

    if HAS_GPU:
        f32_g = f32.cuda()
        f64_g = f64.cuda()
        assert scheduling.runs(f32_g, f32_g, f32_g)
        assert not scheduling.runs(f64_g, f64_g, f64_g)
        assert effective_sinr.runs(f32_g, f32_g)
        assert not effective_sinr.runs(f64_g, f64_g)
        assert power_control.runs(f32_g)
        assert not power_control.runs(f64_g)
        assert link_adaptation.runs(f32_g)
        assert not link_adaptation.runs(f64_g)
        assert phy_abstraction.runs(f32_g, tbl_f32.cuda())
        assert not phy_abstraction.runs(f64_g, tbl_f64.cuda())
        assert metrics.runs(f32_g)
        assert not metrics.runs(f64_g)
        assert topology.runs(xy_f32.cuda(), xy_f32.cuda(), mir_f32.cuda())
        assert not topology.runs(xy_f64.cuda(), xy_f64.cuda(), mir_f64.cuda())


# ---------------------------------------------------------------------------
# 2. CPU vs CUDA parity (non-power-of-two sizes to exercise padding)


@gpu_only
def test_scheduling_cpu_cuda_parity():
    g = torch.Generator().manual_seed(1)
    rl = torch.rand(17, 7, generator=g)
    rc = torch.rand(17, 4, 12, 7, generator=g)
    rp = torch.ones(17, 7)

    c_sched, c_rp, c_pf = scheduling.pf_schedule_sumimo(rl, rc, rp, 0.9, 2)
    g_sched, g_rp, g_pf = scheduling.pf_schedule_sumimo(rl.cuda(), rc.cuda(), rp.cuda(), 0.9, 2)

    assert torch.equal(c_sched, g_sched.cpu())
    torch.testing.assert_close(c_rp, g_rp.cpu(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(c_pf, g_pf.cpu(), rtol=1e-5, atol=1e-5)


@gpu_only
@pytest.mark.parametrize("num_re", [13, 256, 3000])
def test_eesm_cpu_cuda_parity(num_re):
    g = torch.Generator().manual_seed(2)
    sinr = torch.rand(19, num_re, generator=g) * 15.0
    sinr[0] = 0.0  # all-inactive row
    sinr[1, ::2] = 0.0
    beta = 0.5 + torch.rand(19, generator=g) * 5.0

    c_out = effective_sinr.eesm(sinr, beta, 1e-3, 1e3)
    g_out = effective_sinr.eesm(sinr.cuda(), beta.cuda(), 1e-3, 1e3)
    torch.testing.assert_close(c_out, g_out.cpu(), rtol=1e-4, atol=1e-4)


@gpu_only
@pytest.mark.parametrize("fairness", [0.0, 1.0, 2.0])
def test_power_control_cpu_cuda_parity(fairness):
    g = torch.Generator().manual_seed(3)
    pl = 10.0 ** ((torch.rand(15, 6, generator=g) * 25.0 + 85.0) / 10.0)
    sc = torch.randint(0, 200, (15, 6), dtype=torch.int32, generator=g)
    ipn = torch.full((15, 6), 1e-11)
    nre = torch.randint(1, 200, (15, 6), generator=g).to(torch.float32)

    c_ul = power_control.ul_open_loop_pc(pl, sc)
    g_ul = power_control.ul_open_loop_pc(pl.cuda(), sc.cuda())
    torch.testing.assert_close(c_ul, g_ul.cpu(), rtol=1e-5, atol=1e-6)

    c_p, c_u, c_mu = power_control.dl_fair_pc(pl, ipn, nre, 46.0, 0.3, fairness)
    g_p, g_u, g_mu = power_control.dl_fair_pc(pl.cuda(), ipn.cuda(), nre.cuda(), 46.0, 0.3, fairness)
    torch.testing.assert_close(c_p, g_p.cpu(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(c_u, g_u.cpu(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(c_mu, g_mu.cpu(), rtol=1e-3, atol=1e-3)


@gpu_only
def test_link_adaptation_cpu_cuda_parity():
    g = torch.Generator().manual_seed(4)
    off = torch.randn(13, 5, generator=g)
    harq = torch.randint(-1, 2, (13, 5), dtype=torch.int32, generator=g)
    se = torch.rand(13, 5, generator=g) * 20.0
    se_last = torch.randn(13, 5, generator=g) * 5.0
    c_o = link_adaptation.olla_update(off, harq, se, se_last, 0.9, 0.1)
    g_o = link_adaptation.olla_update(off.cuda(), harq.cuda(), se.cuda(), se_last.cuda(), 0.9, 0.1)
    for c_t, g_t in zip(c_o, g_o):
        torch.testing.assert_close(c_t, g_t.cpu(), rtol=1e-5, atol=1e-5)

    tbler = torch.linspace(0.0, 1.0, 29).view(1, 29, 1).expand(13, 29, 5).contiguous()
    nre = torch.randint(0, 100, (13, 5), dtype=torch.int32, generator=g)
    c_m, c_l = link_adaptation.illa_select(tbler, nre, 0.1, 0)
    g_m, g_l = link_adaptation.illa_select(tbler.cuda(), nre.cuda(), 0.1, 0)
    assert torch.equal(c_m, g_m.cpu())
    assert torch.equal(c_l, g_l.cpu())


@gpu_only
@pytest.mark.parametrize("fill", [-2**31, -1, 0, 16, 2**31 - 1])
def test_illa_unscheduled_sentinel_survives_cache_encoding(fill):
    tbler = torch.zeros((2, 16, 2), device="cuda")
    nre = torch.tensor([[0, 4], [4, 0]], device="cuda", dtype=torch.int32)
    chosen, lowest = link_adaptation.illa_select(tbler, nre, fill_mcs_value=fill)
    assert chosen.tolist() == [[fill, 15], [15, fill]]
    assert lowest.tolist() == [[-1, 0], [0, -1]]


@gpu_only
def test_phy_abstraction_cpu_cuda_parity():
    g = torch.Generator().manual_seed(5)
    tbl = torch.linspace(1.0, 0.0, 20).view(1, 1, 1, 1, 20).expand(2, 2, 29, 5, 20).contiguous()
    mcs = torch.randint(0, 29, (11, 4), dtype=torch.int32, generator=g)
    cat = torch.randint(0, 2, (11, 4), dtype=torch.int32, generator=g)
    cbs = torch.randint(100, 500, (11, 4), dtype=torch.int32, generator=g)
    ncb = torch.randint(1, 6, (11, 4), dtype=torch.int32, generator=g)
    sinr = torch.rand(11, 4, generator=g) * 15.0

    c_cb, c_tb = phy_abstraction.phy_get_bler(mcs, cat, cbs, ncb, sinr, tbl, -5.0, 1.0, 100.0, 100.0)
    g_cb, g_tb = phy_abstraction.phy_get_bler(
        mcs.cuda(), cat.cuda(), cbs.cuda(), ncb.cuda(), sinr.cuda(), tbl.cuda(), -5.0, 1.0, 100.0, 100.0
    )
    torch.testing.assert_close(c_cb, g_cb.cpu(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(c_tb, g_tb.cpu(), rtol=1e-6, atol=1e-6)


@gpu_only
@pytest.mark.parametrize("num_bs", [16, 18, 19])
def test_metrics_and_topology_cpu_cuda_parity(num_bs):
    g = torch.Generator().manual_seed(6)
    rxp = torch.randn(37, num_bs, generator=g) * 10.0 - 80.0
    noise = torch.full((37,), -105.0)
    c_srv, c_sinr = metrics.geometry_sinr(rxp, noise)
    g_srv, g_sinr = metrics.geometry_sinr(rxp.cuda(), noise.cuda())
    assert torch.equal(c_srv, g_srv.cpu())
    torch.testing.assert_close(c_sinr, g_sinr.cpu(), rtol=1e-5, atol=1e-5)

    ut = torch.randn(23, 2, generator=g) * 300.0
    bs = torch.randn(num_bs, 2, generator=g) * 500.0
    mir = torch.randn(7, 2, generator=g) * 1000.0
    mir[0] = 0.0
    c_d, c_p = topology.hex_wraparound(ut, bs, mir)
    g_d, g_p = topology.hex_wraparound(ut.cuda(), bs.cuda(), mir.cuda())
    torch.testing.assert_close(c_d, g_d.cpu(), rtol=1e-5, atol=1e-4)
    torch.testing.assert_close(c_p, g_p.cpu(), rtol=1e-5, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. CUDA Graph capture & replay across all 7 SYS custom ops


@gpu_only
def test_all_sys_ops_cuda_graph_capturable():
    # 1. scheduling
    rl = torch.rand(64, 8, device="cuda")
    rc = torch.rand(64, 2, 8, 8, device="cuda")
    rp = torch.ones(64, 8, device="cuda")
    exp, got = _capture_and_replay(lambda: scheduling.pf_schedule_sumimo(rl, rc, rp, 0.9, 2))
    assert torch.equal(exp[0], got[0])
    torch.testing.assert_close(exp[1], got[1])

    # 2. effective_sinr
    sinr = torch.rand(64, 512, device="cuda") * 10.0
    beta = torch.full((64,), 1.5, device="cuda")
    exp, got = _capture_and_replay(lambda: effective_sinr.eesm(sinr, beta, 1e-3, 1e3))
    torch.testing.assert_close(exp, got)

    # 3. power_control (UL + DL)
    pl = torch.full((64, 8), 1e10, device="cuda")
    sc = torch.full((64, 8), 24, dtype=torch.int32, device="cuda")
    exp, got = _capture_and_replay(lambda: power_control.ul_open_loop_pc(pl, sc))
    torch.testing.assert_close(exp, got)

    ipn = torch.full((64, 8), 1e-11, device="cuda")
    nre = torch.full((64, 8), 100.0, device="cuda")
    exp, got = _capture_and_replay(lambda: power_control.dl_fair_pc(pl, ipn, nre, 46.0, 0.3, 1.0))
    torch.testing.assert_close(exp[0], got[0])

    # 4. link_adaptation (OLLA + ILLA)
    off = torch.zeros(64, 8, device="cuda")
    harq = torch.ones(64, 8, dtype=torch.int32, device="cuda")
    se = torch.full((64, 8), 10.0, device="cuda")
    se_last = torch.full((64, 8), 10.0, device="cuda")
    exp, got = _capture_and_replay(lambda: link_adaptation.olla_update(off, harq, se, se_last, 0.9, 0.1))
    torch.testing.assert_close(exp[0], got[0])

    tbler = torch.linspace(0.0, 1.0, 29, device="cuda").view(1, 29, 1).expand(64, 29, 8).contiguous()
    nre_i = torch.full((64, 8), 100, dtype=torch.int32, device="cuda")
    exp, got = _capture_and_replay(lambda: link_adaptation.illa_select(tbler, nre_i, 0.1, 0))
    assert torch.equal(exp[0], got[0])

    # 5. phy_abstraction
    tbl = torch.linspace(1.0, 0.0, 16, device="cuda").view(1, 1, 1, 1, 16).expand(2, 2, 29, 4, 16).contiguous()
    mcs = torch.full((64, 8), 5, dtype=torch.int32, device="cuda")
    cat = torch.zeros((64, 8), dtype=torch.int32, device="cuda")
    cbs = torch.full((64, 8), 200, dtype=torch.int32, device="cuda")
    ncb = torch.full((64, 8), 2, dtype=torch.int32, device="cuda")
    exp, got = _capture_and_replay(
        lambda: phy_abstraction.phy_get_bler(mcs, cat, cbs, ncb, se, tbl, -5.0, 1.0, 100.0, 100.0)
    )
    torch.testing.assert_close(exp[1], got[1])

    # 6. metrics
    rxp = torch.randn(64, 19, device="cuda") * 10.0 - 80.0
    noise = torch.full((64,), -105.0, device="cuda")
    exp, got = _capture_and_replay(lambda: metrics.geometry_sinr(rxp, noise))
    assert torch.equal(exp[0], got[0])
    torch.testing.assert_close(exp[1], got[1])

    # 7. topology
    ut = torch.randn(64, 2, device="cuda") * 200.0
    bs = torch.randn(19, 2, device="cuda") * 400.0
    mir = torch.zeros(7, 2, device="cuda")
    exp, got = _capture_and_replay(lambda: topology.hex_wraparound(ut, bs, mir))
    torch.testing.assert_close(exp[0], got[0])

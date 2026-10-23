"""Tests for `phy/mimo/detection` (Linear, ML, K-Best, EP, MMSE-PIC) against
Sionna 2.2.1, PyTorch reference parity, and CUDA-graph capture."""

import numpy as np
import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.mimo import (
    EPDetector,
    KBestDetector,
    LinearDetector,
    MMSEPICDetector,
    MaximumLikelihoodDetector,
)


def _to_dev(arr, device, cplx=True):
    t = torch.from_numpy(arr)
    if device == "cuda":
        t = t.to(torch.complex64 if cplx else torch.float32)
    return t.to(device)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_linear_detector_matches_sionna(device):
    f = load("phy/mimo/detection.npz")
    y, h, s = _to_dev(f["y"], device), _to_dev(f["h"], device), _to_dev(f["s"], device)
    cdtype = y.dtype
    tol = 1e-12 if device == "cpu" else 1e-4

    for eq in ("lmmse", "zf", "mf"):
        det = LinearDetector(eq, "bit", "app", "qam", 4, dtype=cdtype, device=device)
        assert rel(det(y, h, s), f[f"lin_{eq}_bit_app"]) < tol

    det = LinearDetector("lmmse", "symbol", "app", "qam", 4, dtype=cdtype, device=device)
    assert rel(det(y, h, s), f["lin_lmmse_sym"]) < tol

    det = LinearDetector("lmmse", "symbol", "app", "qam", 4, hard_out=True, dtype=cdtype, device=device)
    assert np.array_equal(det(y, h, s).cpu().numpy(), f["lin_lmmse_sym_hard"])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_ml_detector_matches_sionna(device):
    f = load("phy/mimo/detection.npz")
    y, h, s = _to_dev(f["y"], device), _to_dev(f["h"], device), _to_dev(f["s"], device)
    prior_bit = _to_dev(f["prior_bit"], device, cplx=False)
    prior_sym = _to_dev(f["prior_sym"], device, cplx=False)
    cdtype = y.dtype
    tol = 1e-11 if device == "cpu" else 1e-4

    for meth in ("app", "maxlog"):
        det = MaximumLikelihoodDetector("bit", meth, 2, "qam", 4, dtype=cdtype, device=device)
        assert rel(det(y, h, s), f[f"ml_bit_{meth}"]) < tol
        assert rel(det(y, h, s, prior_bit), f[f"ml_bit_{meth}_prior"]) < tol

    det = MaximumLikelihoodDetector("symbol", "app", 2, "qam", 4, dtype=cdtype, device=device)
    assert rel(det(y, h, s), f["ml_sym_app"]) < tol
    assert rel(det(y, h, s, prior_sym), f["ml_sym_app_prior"]) < tol

    det = MaximumLikelihoodDetector("symbol", "maxlog", 2, "qam", 4, hard_out=True, dtype=cdtype, device=device)
    assert np.array_equal(det(y, h, s).cpu().numpy(), f["ml_sym_hard"])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_kbest_detector_matches_sionna(device):
    f = load("phy/mimo/detection.npz")
    y, h, s = _to_dev(f["y"], device), _to_dev(f["h"], device), _to_dev(f["s"], device)
    cdtype = y.dtype
    tol = 1e-11 if device == "cpu" else 1e-4

    for use_real, tag in [(False, "cplx"), (True, "real")]:
        det = KBestDetector("bit", 2, k=16, constellation_type="qam", num_bits_per_symbol=4,
                            use_real_rep=use_real, dtype=cdtype, device=device)
        assert rel(det(y, h, s), f[f"kbest_{tag}_bit"]) < tol

        det_h = KBestDetector("bit", 2, k=16, constellation_type="qam", num_bits_per_symbol=4,
                              hard_out=True, use_real_rep=use_real, dtype=cdtype, device=device)
        assert np.array_equal(det_h(y, h, s).cpu().numpy(), f[f"kbest_{tag}_bit_hard"])

        det_s = KBestDetector("symbol", 2, k=16, constellation_type="qam", num_bits_per_symbol=4,
                              hard_out=True, use_real_rep=use_real, dtype=cdtype, device=device)
        assert np.array_equal(det_s(y, h, s).cpu().numpy(), f[f"kbest_{tag}_sym_hard"])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_ep_detector_matches_sionna(device):
    f = load("phy/mimo/detection.npz")
    y, h, s = _to_dev(f["y"], device), _to_dev(f["h"], device), _to_dev(f["s"], device)
    rdtype = y.real.dtype
    tol = 1e-10 if device == "cpu" else 5e-3

    det = EPDetector("bit", 4, hard_out=False, l=10, beta=0.9, dtype=rdtype, device=device)
    assert rel(det(y, h, s), f["ep_bit"]) < tol

    det_h = EPDetector("bit", 4, hard_out=True, l=10, beta=0.9, dtype=rdtype, device=device)
    assert np.array_equal(det_h(y, h, s).cpu().numpy(), f["ep_bit_hard"])

    det_s = EPDetector("symbol", 4, hard_out=False, l=10, beta=0.9, dtype=rdtype, device=device)
    assert rel(det_s(y, h, s), f["ep_sym"]) < tol

    det_sh = EPDetector("symbol", 4, hard_out=True, l=10, beta=0.9, dtype=rdtype, device=device)
    assert np.array_equal(det_sh(y, h, s).cpu().numpy(), f["ep_sym_hard"])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_mmse_pic_detector_matches_sionna(device):
    f = load("phy/mimo/detection.npz")
    y, h, s = _to_dev(f["y"], device), _to_dev(f["h"], device), _to_dev(f["s"], device)
    prior_bit = _to_dev(f["prior_bit"], device, cplx=False)
    prior_sym = _to_dev(f["prior_sym"], device, cplx=False)
    cdtype = y.dtype
    tol = 1e-10 if device == "cpu" else 5e-3

    for meth in ("app", "maxlog"):
        det = MMSEPICDetector("bit", meth, num_iter=3, constellation_type="qam",
                              num_bits_per_symbol=4, dtype=cdtype, device=device)
        assert rel(det(y, h, s, prior_bit), f[f"pic_bit_{meth}"]) < tol

    det_s = MMSEPICDetector("symbol", "maxlog", num_iter=2, constellation_type="qam",
                            num_bits_per_symbol=4, dtype=cdtype, device=device)
    assert rel(det_s(y, h, s, prior_sym), f["pic_sym_maxlog"]) < tol

    det_sh = MMSEPICDetector("symbol", "maxlog", num_iter=2, constellation_type="qam",
                             num_bits_per_symbol=4, hard_out=True, dtype=cdtype, device=device)
    assert np.array_equal(det_sh(y, h, s, prior_sym).cpu().numpy(), f["pic_sym_hard"])


@gpu
def test_cuda_detectors_match_torch_reference_and_cuda_graph():
    """Verify all four GPU kernels match their PyTorch references and support CUDA graph replay."""
    torch.manual_seed(42)
    b, m, s = 128, 4, 2
    y = torch.randn(b, m, dtype=torch.complex64, device="cuda")
    h = torch.randn(b, m, s, dtype=torch.complex64, device="cuda")
    a = torch.randn(b, m, m, dtype=torch.complex64, device="cuda") * 0.2
    cov = a @ a.mH + 0.1 * torch.eye(m, dtype=torch.complex64, device="cuda")
    prior = torch.randn(b, s, 4, dtype=torch.float32, device="cuda")

    detectors = [
        ("ml", MaximumLikelihoodDetector("bit", "app", s, "qam", 4, device="cuda"), (y, h, cov)),
        ("kbest", KBestDetector("bit", s, 16, "qam", 4, use_real_rep=True, device="cuda"), (y, h, cov)),
        ("ep", EPDetector("bit", 4, l=6, beta=0.9, device="cuda"), (y, h, cov)),
        ("pic", MMSEPICDetector("bit", "maxlog", 2, "qam", 4, device="cuda"), (y, h, cov, prior)),
    ]

    for name, det, args in detectors:
        # Warmup (compiles kernel)
        ref = det(*args)
        torch.cuda.synchronize()

        # CUDA graph capture and replay
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = det(*args)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.allclose(out, ref, rtol=1e-5, atol=1e-5), f"{name} CUDA graph mismatch"

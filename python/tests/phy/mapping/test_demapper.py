"""`Demapper` against Sionna 2.2.1, on CPU (the reference version) and GPU
(the kernels), with gradients."""

import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.mapping import Constellation, Demapper

SIONNA = load("phy/mapping/demapper.npz")
CASES = sorted({key.split("/")[0] for key in SIONNA if "/" in key})


def run(case, precision, device):
    """Our demapper on one Sionna case: `(llr, grad_y, grad_no)`."""
    f = {key: SIONNA[f"{case}/{precision}/{key}"]
         for key in ("y", "no", "points", "llr", "grad_y", "grad_no", "maxlog")}
    y = torch.tensor(f["y"], device=device, requires_grad=True)
    no = torch.tensor(f["no"], device=device, requires_grad=True)
    points = torch.tensor(f["points"], device=device)
    c = Constellation("custom", points.numel().bit_length() - 1, points=points,
                      dtype=points.dtype)
    llr = Demapper("maxlog" if f["maxlog"] else "app", constellation=c)(y, no)
    llr.sum().backward()
    return f, llr, y.grad, no.grad


@pytest.mark.parametrize("case", CASES)
def test_cpu_double_matches_sionna(case):
    f, llr, grad_y, grad_no = run(case, "double", "cpu")
    assert rel(llr, f["llr"]) < 1e-12
    assert rel(grad_y, f["grad_y"]) < 1e-10
    assert rel(grad_no, f["grad_no"]) < 1e-10 or abs(f["grad_no"]).max() == 0


@pytest.mark.parametrize("case", CASES)
def test_cpu_single_matches_sionna(case):
    f, llr, grad_y, grad_no = run(case, "single", "cpu")
    assert rel(llr, f["llr"]) < 2e-5
    assert rel(grad_y, f["grad_y"]) < 2e-5
    assert rel(grad_no, f["grad_no"]) < 2e-5 or abs(f["grad_no"]).max() == 0


@gpu
@pytest.mark.parametrize("case", [c for c in CASES if not c.startswith("pam8")])
def test_gpu_matches_sionna(case):
    f, llr, grad_y, grad_no = run(case, "single", "cuda")
    assert rel(llr, f["llr"]) < 2e-5
    assert rel(grad_y, f["grad_y"]) < 2e-5
    assert rel(grad_no, f["grad_no"]) < 2e-5 or abs(f["grad_no"]).max() == 0


def test_gradients_match_finite_differences():
    torch.manual_seed(0)
    d = Demapper("app", "qam", 4, dtype=torch.complex128)
    y = torch.randn(3, 5, dtype=torch.complex128, requires_grad=True)
    no = torch.rand(3, 1, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda y, no: d(y, no + 0.1), (y, no))


def test_zero_noise_gives_finite_llrs():
    # Sionna clamps `no` to the smallest normal float; the LLRs stay finite in
    # double precision and still point at the nearest constellation point.
    d = Demapper("maxlog", "qam", 4, dtype=torch.complex128)
    x = d.constellation()[torch.tensor([0, 5, 10, 15])]
    llr = d(x + 0.01, 0.0)
    assert torch.isfinite(llr).all()
    bits = torch.tensor([[(m >> (3 - i)) & 1 for i in range(4)] for m in (0, 5, 10, 15)])
    assert torch.equal((llr > 0).long(), bits.flatten())


def test_hard_out_decides_the_sign():
    d = Demapper("app", "qam", 4, dtype=torch.complex128)
    y = torch.randn(4, 10, dtype=torch.complex128)
    llr = d(y, 0.1)
    hard = Demapper("app", "qam", 4, hard_out=True, dtype=torch.complex128)(y, 0.1)
    assert torch.equal(hard, (llr > 0).to(llr.dtype))


def test_torch_compile_agrees():
    d = Demapper("maxlog", "qam", 4)
    y, no = torch.randn(2, 64, dtype=torch.complex64), torch.tensor(0.2)
    compiled = torch.compile(d, fullgraph=True)
    assert torch.equal(compiled(y, no), d(y, no))


def test_mismatched_precision_is_refused():
    with pytest.raises(TypeError):
        Demapper("app", "qam", 4)(torch.randn(8, dtype=torch.complex128), 0.1)


# ---------------------------------------------------------------------------
# Priors and trainable constellations: the PyTorch path

PRIOR = load("phy/mapping/demapper_prior.npz")
PRIOR_CASES = sorted({key.split("/")[0] for key in PRIOR
                      if "/" in key and not key.startswith("trainable")})


@pytest.mark.parametrize("case", PRIOR_CASES)
def test_priors_match_sionna(case):
    f = {key: torch.from_numpy(PRIOR[f"{case}/{key}"])
         for key in ("y", "no", "prior", "points", "llr", "grad_y", "grad_no", "grad_prior")}
    y, no, prior = (f[k].clone().requires_grad_() for k in ("y", "no", "prior"))
    c = Constellation("custom", f["points"].numel().bit_length() - 1, points=f["points"],
                      dtype=torch.complex128)
    method = "maxlog" if PRIOR[f"{case}/maxlog"] else "app"
    llr = Demapper(method, constellation=c, dtype=torch.complex128)(y, no, prior)
    llr.sum().backward()
    assert rel(llr, f["llr"]) < 1e-14
    for got, key in ((y.grad, "grad_y"), (no.grad, "grad_no"), (prior.grad, "grad_prior")):
        assert rel(got, f[key]) < 1e-14, key


@pytest.mark.parametrize("method", ["app", "maxlog"])
def test_trainable_constellation_matches_sionna(method):
    f = {key: torch.from_numpy(PRIOR[f"trainable_{method}/{key}"])
         for key in ("raw", "y", "llr", "grad_raw")}
    raw = f["raw"].clone().requires_grad_()
    c = Constellation("custom", 4, points=raw, normalize=True, center=True,
                      dtype=torch.complex128)
    llr = Demapper(method, constellation=c, dtype=torch.complex128)(
        f["y"], torch.tensor(0.3, dtype=torch.float64))
    (llr * torch.linspace(-1, 1, llr.numel(), dtype=torch.float64).reshape(llr.shape)).sum().backward()
    assert rel(llr, f["llr"]) < 1e-14
    assert rel(raw.grad, f["grad_raw"]) < 1e-13


@pytest.mark.parametrize("method", ["app", "maxlog"])
def test_both_paths_agree(method):
    # A zero prior changes nothing but sends the call down the PyTorch path:
    # the engine and Sionna's formulation must give the same LLRs and
    # gradients.
    d = Demapper(method, "qam", 6, dtype=torch.complex128)
    y = torch.randn(4, 30, dtype=torch.complex128)
    no = 0.05 + torch.rand(4, 30, dtype=torch.float64)
    engine = _with_grads(d, y, no)
    pytorch = _with_grads(d, y, no, prior=torch.zeros(6, dtype=torch.float64))
    for a, b in zip(engine, pytorch):
        assert rel(a, b) < 1e-12


def test_prior_gradients_match_finite_differences():
    d = Demapper("app", "qam", 4, dtype=torch.complex128)
    y = torch.randn(2, 3, dtype=torch.complex128)
    prior = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda p: d(y, 0.2, p), (prior,))


def test_torch_compile_with_a_prior():
    d = Demapper("app", "qam", 4)
    y, prior = torch.randn(2, 64, dtype=torch.complex64), torch.randn(4)
    assert torch.allclose(torch.compile(d, fullgraph=True)(y, 0.2, prior), d(y, 0.2, prior))


# ---------------------------------------------------------------------------
# The kernels against the reference version, and the operation contract


@gpu
@pytest.mark.parametrize("k", [2, 4, 6, 8])
@pytest.mark.parametrize("method", ["app", "maxlog"])
def test_gpu_matches_the_reference(k, method):
    torch.manual_seed(k)
    d = Demapper(method, "qam", k)
    y = torch.randn(3, 333, dtype=torch.complex64) * 0.8
    no = 0.01 + torch.rand(3, 333)
    llr_ref, gy_ref, gno_ref = _with_grads(d, y, no)
    llr, gy, gno = _with_grads(d.cuda(), y.cuda(), no.cuda())
    assert rel(llr, llr_ref) < 1e-5
    assert rel(gy, gy_ref) < 1e-4
    assert rel(gno, gno_ref) < 1e-4


def _with_grads(d, y, no, prior=None):
    y, no = y.clone().requires_grad_(), no.clone().requires_grad_()
    g = torch.linspace(-1, 1, y.numel() * d.constellation.num_bits_per_symbol, device=y.device,
                       dtype=y.real.dtype)
    llr = d(y, no, prior)
    (llr.flatten() * g).sum().backward()
    return llr.detach().cpu(), y.grad.cpu(), no.grad.cpu()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_empty_input(device):
    llr = Demapper("app", "qam", 4, device=device)(
        torch.zeros(3, 0, dtype=torch.complex64, device=device), 0.1)
    assert llr.shape == (3, 0)


@gpu
@pytest.mark.parametrize("kind,k,dtype", [("pam", 3, torch.complex64),     # odd bits
                                          ("qam", 10, torch.complex64),    # more than 8
                                          ("qam", 4, torch.complex128)])   # double precision
def test_gpu_runs_what_the_kernels_do_not_cover(kind, k, dtype):
    # These take the PyTorch path on the GPU, and must agree with the CPU.
    d = Demapper("app", kind, k, dtype=dtype)
    y = torch.randn(3, 70, dtype=dtype)
    no = 0.05 + torch.rand(3, 70, dtype=dtype.to_real())
    expected = _with_grads(d, y, no)
    got = _with_grads(d.cuda(), y.cuda(), no.cuda())
    for a, b in zip(got, expected):
        assert rel(a, b) < 1e-4


@gpu
def test_misaligned_slices_need_no_new_kernel():
    # Inputs 8 bytes into a buffer are copied to an aligned one, so they reuse
    # the kernel an aligned input loaded rather than compiling their own.
    from sionna_rs import _native

    d = Demapper("app", "qam", 4, device="cuda")
    big = torch.randn(4 * 64 + 2, dtype=torch.complex64, device="cuda")
    d(big[:64], 0.1)
    torch.cuda.synchronize()
    before = sum(_native.kernel_cache.stats()[:2])
    for offset in (1, 2):
        d(big[offset:offset + 64], 0.1)
    torch.cuda.synchronize()
    assert sum(_native.kernel_cache.stats()[:2]) == before


@gpu
def test_cuda_graph_capture_and_replay():
    d = Demapper("maxlog", "qam", 6, device="cuda")
    y = torch.randn(4, 128, dtype=torch.complex64, device="cuda")
    no = torch.tensor(0.1, device="cuda")
    d(y, no)  # load the kernel before capturing
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        llr = d(y, no)
    y.copy_(torch.randn_like(y))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(llr, d(y, no))


@gpu
def test_gpu_torch_compile_agrees():
    d = Demapper("app", "qam", 4, device="cuda")
    y = torch.randn(2, 64, dtype=torch.complex64, device="cuda")
    no = torch.tensor(0.2, device="cuda")
    assert torch.equal(torch.compile(d, fullgraph=True)(y, no), d(y, no))

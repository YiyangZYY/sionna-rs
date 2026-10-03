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


def test_unsupported_inputs_are_refused():
    d = Demapper("app", "qam", 4)
    y = torch.randn(8, dtype=torch.complex64)
    with pytest.raises(NotImplementedError):
        d(y, 0.1, prior=torch.zeros(4))
    trainable = Constellation("custom", 2, points=torch.nn.Parameter(torch.randn(4, dtype=torch.complex64)))
    with pytest.raises(NotImplementedError):
        Demapper("app", constellation=trainable)(y, 0.1)
    with pytest.raises(TypeError):
        d(y.to(torch.complex128), 0.1)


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


def _with_grads(d, y, no):
    y, no = y.clone().requires_grad_(), no.clone().requires_grad_()
    g = torch.linspace(-1, 1, y.numel() * d.constellation.num_bits_per_symbol, device=y.device)
    llr = d(y, no)
    (llr.flatten() * g).sum().backward()
    return llr.detach().cpu(), y.grad.cpu(), no.grad.cpu()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_empty_input(device):
    llr = Demapper("app", "qam", 4, device=device)(
        torch.zeros(3, 0, dtype=torch.complex64, device=device), 0.1)
    assert llr.shape == (3, 0)


@gpu
def test_gpu_refuses_what_the_kernel_cannot_run():
    y = torch.randn(64, dtype=torch.complex64, device="cuda")
    with pytest.raises(NotImplementedError):
        Demapper("app", "pam", 3, device="cuda")(y, 0.1)  # odd bits per symbol
    with pytest.raises(NotImplementedError):
        d = Demapper("app", "qam", 4, dtype=torch.complex128, device="cuda")
        d(y.to(torch.complex128), 0.1)  # float64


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

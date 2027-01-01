"""Analytic EESM limits and derivatives from Sionna 2.2.1 sys/effective_sinr.py."""

import pytest
import torch
from conftest import gpu

from sionna_rs.sys import EESM


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("per_stream", [False, True])
def test_high_sinr_preserves_constant_rows_and_gradients(device, dtype, per_stream):
    eesm = EESM(dtype=dtype, device=device)
    # One active stream and one empty stream for each user. The two active
    # REs share the derivative equally unless the clamp is saturated.
    levels = torch.tensor([0., 1e-6, 10., 150., 200., 500., 2000., torch.inf], device=device, dtype=dtype)
    x = levels.new_zeros((1, 3, len(levels), 2))
    x[:, :2, :, 0] = levels
    x[:, 2, :, 0] = -1.
    inferred = eesm(x, mcs_index=0, per_stream=per_stream)
    out = eesm(x.requires_grad_(), mcs_index=0, per_stream=per_stream)
    expected = torch.where(levels > 0, levels.clamp(1e-3, 1e3), 0.)
    if per_stream:
        expected = torch.stack((expected, torch.zeros_like(expected)), -1)
    torch.testing.assert_close(inferred, expected)
    torch.testing.assert_close(out, expected)
    out.sum().backward()
    grad = torch.zeros_like(x)
    grad[:, :2, 2:6, 0] = .5
    torch.testing.assert_close(x.grad, grad)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_unequal_high_sinr_shift_and_gradients(device):
    eesm = EESM(device=device)
    x = torch.tensor([200., 201., 203.], device=device).reshape(1, 3, 1, 1).requires_grad_()
    beta = eesm.beta_tensor[0, 0].double()
    logits = -x.detach().double().flatten() / beta
    expected = -beta * (logits.logsumexp(0) - logits.new_tensor(3.).log())
    out = eesm(x, mcs_index=0)
    torch.testing.assert_close(out.squeeze(), expected.float())
    torch.testing.assert_close(eesm(x.detach(), mcs_index=0), out)
    out.sum().backward()
    torch.testing.assert_close(x.grad.flatten(), logits.softmax(0).float())

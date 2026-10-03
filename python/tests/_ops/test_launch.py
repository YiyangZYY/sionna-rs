"""What every custom op does to its tensors before the engine sees them:
alignment, padding to whole kernel blocks, and the device facts."""

import torch
from conftest import gpu

from sionna_rs._ops import launch


def test_aligned_keeps_an_aligned_contiguous_tensor():
    t = torch.arange(8.0)
    assert launch.aligned(t) is t


def test_aligned_copies_a_misaligned_slice():
    t = torch.arange(9.0, dtype=torch.float32)[1:]  # starts 4 bytes in
    out = launch.aligned(t)
    assert out.data_ptr() % 16 == 0
    assert torch.equal(out, t)


def test_aligned_makes_a_transpose_contiguous():
    t = torch.arange(6.0).reshape(2, 3).T
    out = launch.aligned(t)
    assert out.is_contiguous() and torch.equal(out, t)


def test_cpu_works_in_single_rows():
    t = torch.zeros(100, 2)
    assert launch.block_rows(t) == 1
    assert launch.padded(t) is t


def test_padded_fills_up_to_a_whole_block(monkeypatch):
    monkeypatch.setattr(launch, "block_rows", lambda t: 64)
    t = torch.randn(100, 2)
    out = launch.padded(t, fill=1.0)
    assert out.shape == (128, 2)
    assert torch.equal(out[:100], t)
    assert torch.all(out[100:] == 1.0)


def test_padded_leaves_whole_blocks_alone(monkeypatch):
    monkeypatch.setattr(launch, "block_rows", lambda t: 64)
    t = torch.randn(128)
    assert launch.padded(t) is t


def test_raw_on_cpu():
    assert launch.raw(torch.zeros(1, dtype=torch.float64)) == ("float64", "cpu", 0, 0)


@gpu
def test_raw_and_block_rows_on_a_gpu():
    t = torch.zeros(1, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    assert launch.raw(t) == ("float32", "cuda", t.device.index, stream)
    assert launch.block_rows(t) == launch.CUDA_BLOCK == 64

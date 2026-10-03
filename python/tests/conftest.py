"""Shared test helpers: the committed Sionna test vectors, and device marks."""

from pathlib import Path

import numpy as np
import pytest
import torch

from sionna_rs import _native

FIXTURES = Path(__file__).parents[2] / "fixtures"

# GPU tests need a GPU and a build with the CUDA kernels.
has_gpu = torch.cuda.is_available() and _native.HAS_CUDA
gpu = pytest.mark.skipif(not has_gpu, reason="needs a CUDA GPU and a build with --features cuda")


def load(path: str) -> dict[str, np.ndarray]:
    """A fixture file, `fixtures/<path>`, as a dict of arrays."""
    with np.load(FIXTURES / path) as f:
        return dict(f)


def rel(a, b) -> float:
    """Largest difference between `a` and `b`, relative to the scale of `b`."""
    a = np.asarray(a.detach().cpu() if isinstance(a, torch.Tensor) else a)
    b = np.asarray(b)
    if np.iscomplexobj(a) or np.iscomplexobj(b):
        a, b = np.stack([a.real, a.imag]), np.stack([b.real, b.imag])
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))

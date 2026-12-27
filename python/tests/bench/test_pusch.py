"""CPU checks for the PUSCH timing protocol and its preflight checks."""

from pathlib import Path
import runpy
from statistics import median

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[3] / "bench/links/pusch.py"
benchmark = runpy.run_path(str(SCRIPT))


def test_rejects_reused_graph_outputs():
    bits = torch.zeros(2, 1, 128)

    def replay():
        bits.logical_not_()
        return bits, bits.clone(), torch.ones(2, 1, dtype=torch.bool)

    with pytest.raises(ValueError, match="overwrote"):
        benchmark["check_outputs"]("graph", replay, 2, 128)


def test_rejects_frozen_random_source():
    def replay():
        bits = torch.zeros(2, 1, 128)
        return bits, bits.clone(), torch.ones(2, 1, dtype=torch.bool)

    with pytest.raises(ValueError, match="repeated"):
        benchmark["check_outputs"]("graph", replay, 2, 128)


def test_rotating_order_and_latency_samples(monkeypatch):
    calls = []
    fences = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: fences.append(len(calls)))

    def slot(name):
        calls.append(name)
        bits = torch.full((2, 1, 128), float(len(calls) % 2))
        return bits, bits.clone(), torch.ones(2, 1, dtype=torch.bool)

    paths = {key: lambda k=key: slot(k) for key in "abc"}
    results = benchmark["bench_gpu"](paths, 2, 128)
    preflight = 3 * (benchmark["WARMUP"] + 2)
    assert calls[preflight:preflight + 9] == list("abc" + "bca" + "cab")
    assert fences == list(range(preflight, len(calls) + 1))
    for path in paths:
        stats = results[path]
        assert len(stats["samples_ms"]) == benchmark["REPS"]
        assert median(stats["samples_ms"]) == stats["median_ms"] <= stats["p95_ms"]

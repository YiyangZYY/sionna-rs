"""The package imports and is built from the engine it ships with."""

from importlib.metadata import version
import json
import sys

import sionna_rs
from sionna_rs import doctor


def test_version_matches_engine():
    assert sionna_rs.__version__ == version("sionna-rs")


def test_doctor_checks_native_cpu_forward_and_backward(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["doctor"])
    assert doctor.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] and report["device"] == "cpu"
    assert report["package"] == report["engine"]


def test_doctor_refuses_cuda_fallback(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["doctor", "--device", "cuda"])
    monkeypatch.setattr(doctor._native, "HAS_CUDA", False)
    assert doctor.main() == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["ok"] and "CPU-only" in report["error"]


"""Pointing cutile at the shipped kernels, with the engine and the toolkit
replaced by stand-ins so it runs on any machine."""

import os
import shutil
from types import SimpleNamespace

import pytest

from sionna_rs import _kernel_cache as kc


@pytest.fixture
def no_toolkit(monkeypatch):
    """A machine where cutile would find no `tileiras` anywhere."""
    for var in ("CUTILE_TILEIRAS_PATH", "CUDA_TOOLKIT_PATH", "CUDA_HOME"):
        monkeypatch.setenv(var, "")  # so teardown restores the variable...
        monkeypatch.delenv(var)  # ...even when `setup` sets it
    monkeypatch.setattr(kc, "TOOLKITS", [])
    monkeypatch.setattr(shutil, "which", lambda name: None)


def native(has_cuda=True):
    """Stands in for `_native`: records the cache folders it is pointed at."""
    dirs = []
    return SimpleNamespace(HAS_CUDA=has_cuda, kernel_cache=SimpleNamespace(use_dir=dirs.append)), dirs


def shipped(tmp_path, stand_in=True):
    kernels = tmp_path / "kernels"
    kernels.mkdir()
    if stand_in:
        (kernels / "tileiras").write_text("#!/bin/sh\n")
    return kernels


def toolkit(tmp_path):
    (tmp_path / "cuda" / "bin").mkdir(parents=True)
    (tmp_path / "cuda" / "bin" / "tileiras").write_text("")
    return str(tmp_path / "cuda")


def test_no_toolkit_means_no_tileiras(no_toolkit):
    assert not kc._has_tileiras()


def test_tileiras_is_found_by_variable_or_toolkit(no_toolkit, monkeypatch, tmp_path):
    found = toolkit(tmp_path)
    monkeypatch.setenv("CUDA_HOME", found)
    assert kc._has_tileiras()
    monkeypatch.delenv("CUDA_HOME")
    monkeypatch.setattr(kc, "TOOLKITS", [found])
    assert kc._has_tileiras()


def test_tileiras_is_found_on_the_path(no_toolkit, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: f"/bin/{name}")
    assert kc._has_tileiras()


def test_without_a_toolkit_cutile_gets_the_stand_in(no_toolkit, tmp_path):
    fake, dirs = native()
    kernels = shipped(tmp_path)
    kc.setup(fake, kernels)
    assert dirs == [kernels]
    assert os.environ["CUTILE_TILEIRAS_PATH"] == str(kernels / "tileiras")


def test_a_real_toolkit_is_left_in_charge(no_toolkit, monkeypatch, tmp_path):
    monkeypatch.setenv("CUDA_HOME", toolkit(tmp_path))
    fake, dirs = native()
    kernels = shipped(tmp_path)
    kc.setup(fake, kernels)
    assert dirs == [kernels]
    assert "CUTILE_TILEIRAS_PATH" not in os.environ


def test_a_development_build_keeps_the_default_cache(no_toolkit, tmp_path):
    fake, dirs = native()
    kc.setup(fake, tmp_path / "kernels")  # never filled
    assert dirs == []
    assert "CUTILE_TILEIRAS_PATH" not in os.environ


def test_a_cpu_build_skips_the_cache(no_toolkit, tmp_path):
    fake, dirs = native(has_cuda=False)
    kc.setup(fake, shipped(tmp_path))
    assert dirs == []

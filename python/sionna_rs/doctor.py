"""Check the installed engine with a small native QPSK round trip and backward pass.

Run `python -m sionna_rs.doctor` for CPU or add `--device cuda` to require
accelerated execution. The probe uses the Sionna 2.2.1 QAM bit convention.
"""

import argparse
from importlib.metadata import version
import json
import sys

import torch

from sionna_rs import _kernel_cache, _native
from sionna_rs._ops.phy.mapping import runs
from sionna_rs.phy.mapping import Demapper, Mapper


def _check(device: str) -> None:
    if _native.VERSION != version("sionna-rs"):
        raise RuntimeError("engine and package versions differ, reinstall the wheel")
    if device == "cuda":
        if not _native.HAS_CUDA:
            raise RuntimeError("this engine is CPU-only, install a CUDA build")
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch cannot access CUDA, check the PyTorch build and driver")

    bits = torch.tensor([[0, 0, 0, 1, 1, 0, 1, 1]], device=device)
    y = Mapper("qam", 2, device=device)(bits).requires_grad_()
    demapper = Demapper("app", "qam", 2, device=device)
    if not runs(y, demapper.constellation.points):
        raise RuntimeError("native demapping is unavailable for this device")
    llr = demapper(y, 0.5)
    torch.testing.assert_close(llr, (2 * bits.float() - 1) * 4)
    # At unit symbol energy the QPSK LLR slopes are -2*sqrt(2)/N0.
    grad, = torch.autograd.grad(llr.sum(), y)
    slope = -4 * 2**0.5
    torch.testing.assert_close(grad, torch.full_like(y, complex(slope, slope)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    report = {
        "package": version("sionna-rs"),
        "engine": _native.VERSION,
        "extension": _native.__file__,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "native_cuda": _native.HAS_CUDA,
        "bundled_kernels": _kernel_cache.KERNELS.is_dir(),
        "device": args.device,
    }
    try:
        _check(args.device)
        if args.device == "cuda":
            report["gpu"] = torch.cuda.get_device_name()
        report["ok"] = True
    except (RuntimeError, AssertionError, OSError) as exc:
        report.update(ok=False, error=str(exc))
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

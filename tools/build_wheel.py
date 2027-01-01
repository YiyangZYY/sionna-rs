"""Build and inspect a CPU or CUDA wheel without modifying the developer install.

Run from the checkout with Python 3.12+ and maturin. --cuda builds the
kernel cache using the exact extension that will be packaged.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / "python"


def _package(command, stage):
    # Both feature sets write target/release/libsionna_rs.so. Cargo releases
    # its lock before maturin copies that file into the wheel. Serialize this
    # step across builds in a checkout, leaving cache generation independent.
    with Path(__file__).open("rb") as lock:
        if os.name == "posix":
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run(command, cwd=stage, check=True)


def check_wheel(path: Path, cuda: bool) -> None:
    """Catch missing notices, bytecode and CPU/CUDA packaging mixups."""
    with ZipFile(path) as wheel:
        names = set(wheel.namelist())
        metadata = next(name for name in names if name.endswith(".dist-info/METADATA"))
        for name in ("LICENSE", "NOTICE"):
            entry = f"{Path(metadata).parent}/licenses/{name}"
            if wheel.read(entry) != (ROOT / name).read_bytes():
                raise ValueError(f"wrong {name} in {path}")
        if any(name.endswith(".pyc") or "__pycache__/" in name for name in names):
            raise ValueError("wheel contains Python bytecode")
        kernels = {name for name in names if name.startswith("sionna_rs/kernels/")}
        if not cuda and kernels:
            raise ValueError("CPU wheel contains CUDA kernels")
        if cuda:
            if not any(name.endswith(".cubin") for name in kernels):
                raise ValueError("missing CUDA kernels")
            if not (wheel.getinfo("sionna_rs/kernels/tileiras").external_attr >> 16) & 0o111:
                raise ValueError("the bundled tileiras must be executable")


def build(cuda: bool, out: Path, arch: list[str] | None) -> None:
    # Keep ../Cargo.toml and the Rust source paths stable for cutile cache keys.
    # Only stage the Python sources, so a local CUDA cache never enters a CPU wheel.
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".wheel-stage-") as temp:
        stage = Path(temp)
        for name in ("pyproject.toml", "LICENSE", "NOTICE"):
            shutil.copyfile(PYTHON / name, stage / name)
        skip = ["__pycache__", "*.pyc", "*.so", "*.pyd", "kernels"]
        shutil.copytree(PYTHON / "sionna_rs", stage / "sionna_rs",
                        ignore=shutil.ignore_patterns(*skip))
        features = "python,cuda" if cuda else "python"
        command = ["maturin", "build", "--release", "--locked", "--features", features,
                   "--out", "wheels", "-i", sys.executable]
        _package(command, stage)
        wheel, = (stage / "wheels").glob("*.whl")
        if cuda:
            # A previous editable build can have different cutile keys even
            # when the number of kernels and the package version agree.
            with ZipFile(wheel) as archive:
                native, = (n for n in archive.namelist() if n.startswith("sionna_rs/_native."))
                extension = Path(archive.extract(native, stage))
            generate = [sys.executable, str(ROOT / "tools/kernel_cache.py"), "--stage", str(stage)]
            for target in arch or []:
                generate.extend(["--arch", target])
            subprocess.run(generate, cwd=stage, check=True, env=dict(os.environ, PYTHONPATH=str(stage)))
            _package(command, stage)
            with ZipFile(wheel) as archive:
                if archive.read(native) != extension.read_bytes():
                    raise ValueError("native extension changed while generating CUDA kernels")
                expected = {p.relative_to(stage).as_posix() for p in (stage / "sionna_rs/kernels").rglob("*.cubin")}
                if expected != {name for name in archive.namelist() if name.endswith(".cubin")}:
                    raise ValueError("packaged kernels differ from the generated cache")
        check_wheel(wheel, cuda)
        out.mkdir(parents=True, exist_ok=True)
        print(shutil.copy2(wheel, out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="compile and bundle CUDA kernels")
    parser.add_argument("--arch", action="append", help="CUDA architecture, e.g. sm_86. Repeat for several.")
    parser.add_argument("--out", type=Path, help="default dist/cpu, dist/cuda or dist/<arch>")
    args = parser.parse_args()
    if args.arch and not args.cuda:
        parser.error("--arch requires --cuda")
    folder = args.arch[0] if args.arch and len(args.arch) == 1 else ("cuda" if args.cuda else "cpu")
    build(args.cuda, args.out or ROOT / "dist" / folder, args.arch)

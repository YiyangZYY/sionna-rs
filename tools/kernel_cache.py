"""Fills the kernel cache the wheel ships: `python/sionna_rs/kernels/`.

Compiles every kernel for every GPU architecture `tileiras` supports, without
launching anything, so no GPU is needed (`fill` in
`src/cuda/kernel_cache.rs`). Then writes the stand-in `tileiras` that
`sionna_rs/_kernel_cache.py` uses on machines without the CUDA toolkit.

Run before building a release wheel, after `maturin develop --release
--features python,cuda`, on a machine with the CUDA toolkit (about 7 minutes):

    python tools/kernel_cache.py

The keys include the kernels' source paths, so rerun it after any change to a
kernel, or to where one lives.
"""

import os
import shutil
import stat
import subprocess
import sys
import time

from sionna_rs import _native
from sionna_rs._kernel_cache import KERNELS

# Every architecture tileiras 13.3 compiles for (`tileiras --help`).
TARGETS = ["sm_80", "sm_86", "sm_87", "sm_88", "sm_89", "sm_90",
           "sm_100", "sm_103", "sm_110", "sm_120", "sm_121"]

if not _native.HAS_CUDA:
    sys.exit("build sionna_rs with --features python,cuda first")
if os.environ.get("CUTILE_TILEIRAS_PATH", "").startswith(str(KERNELS)):
    sys.exit("this needs the real tileiras, not the stand-in")

if KERNELS.exists():
    for p in KERNELS.rglob("*"):  # a shipped cache may be read-only
        p.chmod(p.stat().st_mode | stat.S_IWUSR)
    shutil.rmtree(KERNELS)
_native.kernel_cache.use_dir(KERNELS)  # recreated empty

start = time.perf_counter()
per_target = 0
for target in TARGETS:
    per_target = len(_native.kernel_cache.fill(target))
    print(f"{target:>7}: {per_target} kernels")
compiled, _, written, errors = _native.kernel_cache.stats()
size = sum(p.stat().st_size for p in KERNELS.rglob("*") if p.is_file())
print(f"compiled {compiled} kernels in {time.perf_counter() - start:.0f} s: "
      f"{written} entries, {size / 1e6:.1f} MB, {errors} I/O errors")
assert written == compiled == per_target * len(TARGETS) and errors == 0

# The stand-in: the real tileiras' answers, recorded now.
real = shutil.which("tileiras") or os.path.join(
    os.environ.get("CUDA_TOOLKIT_PATH", "/usr/local/cuda"), "bin", "tileiras")
answers = {flag: subprocess.run([real, flag], capture_output=True, text=True, check=True).stdout
           for flag in ("--version", "--list-versions")}
stand_in = KERNELS / "tileiras"
stand_in.write_text(
    "#!/bin/sh\n"
    "# Stand-in for the tileiras that compiled the kernels in this directory\n"
    "# (written by tools/kernel_cache.py). It answers cutile's two questions\n"
    "# and compiles nothing.\n"
    'case "$1" in\n'
    f"  --version) cat <<'END'\n{answers['--version']}END\n  ;;\n"
    f"  --list-versions) cat <<'END'\n{answers['--list-versions']}END\n  ;;\n"
    '  *) echo "sionna_rs: this kernel is not in the shipped cache;'
    ' install the CUDA toolkit (13.2 or newer) to compile it" >&2; exit 1 ;;\n'
    "esac\n")
stand_in.chmod(stand_in.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
print(f"stand-in for {real} written to {stand_in}")

"""Points cutile at the compiled kernels this package ships, at import.

cutile compiles a kernel at its first launch with `tileiras` from the CUDA
toolkit. A wheel carries every kernel already compiled, in `kernels/`
(`tools/kernel_cache.py` fills it at build time), so users need no toolkit.

Without a real `tileiras`, cutile is pointed at the stand-in script in
`kernels/`: it answers the two questions cutile asks before reading its cache
(`--version` and `--list-versions`) as the real one did, and compiles nothing.
A development build has no `kernels/`, and cutile keeps its default cache.
"""

import os
import shutil
from pathlib import Path

from sionna_rs import _native

KERNELS = Path(__file__).parent / "kernels"


# Where cutile looks for a toolkit after the environment variables, in order.
TOOLKITS = [f"/usr/local/cuda-13.{minor}" for minor in (5, 4, 3, 2)]
TOOLKITS += ["/usr/local/cuda-13", "/usr/local/cuda", "/opt/cuda"]


def _has_tileiras() -> bool:
    """Whether cutile would find a real `tileiras`, in its own lookup order."""
    if os.environ.get("CUTILE_TILEIRAS_PATH"):
        return True
    toolkits = [os.environ.get(v) for v in ("CUDA_TOOLKIT_PATH", "CUDA_HOME")] + TOOLKITS
    candidates = [Path(t, "bin", "tileiras") for t in toolkits if t]
    return shutil.which("tileiras") is not None or any(c.is_file() for c in candidates)


def setup(native=_native, kernels: Path = KERNELS) -> None:
    """Points `native`'s kernel cache at `kernels`, if this build has CUDA and
    the folder exists, and cutile at the stand-in when no `tileiras` is found."""
    if not (native.HAS_CUDA and kernels.is_dir()):
        return
    native.kernel_cache.use_dir(kernels)
    if not _has_tileiras() and (kernels / "tileiras").is_file():
        os.environ["CUTILE_TILEIRAS_PATH"] = str(kernels / "tileiras")


setup()

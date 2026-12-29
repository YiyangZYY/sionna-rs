"""sionna-rs: NVIDIA Sionna's PHY, SYS and RT, with the engine in Rust and CUDA.

The public API mirrors Sionna's module tree (`sionna_rs.phy`, `sionna_rs.sys`,
`sionna_rs.rt`). The compiled engine is `sionna_rs._native`; it is not public.
"""

from sionna_rs import _kernel_cache, _native  # noqa: F401  (sets up the kernels)

__version__ = _native.VERSION


def __getattr__(name):
    if name == "Network":
        from .rt import Network

        return Network
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

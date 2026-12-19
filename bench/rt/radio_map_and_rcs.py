"""RT RadioMapSolver & RCSSolver in Sionna RT 2.2.1 and in sionna-rs, on the same GPU.

Times multi-bounce planar radio-map tracing (`RadioMapSolver` at 100k and 500k
rays) and 5-SP TR 38.901 `RCSSolver` sensing evaluation.

    python bench/rt/radio_map_and_rcs.py
"""

from __future__ import annotations

import time

import torch

import sionna_rs.rt as rs_rt
from sionna_rs.rt import rcs as rs_rcs_mod

try:
    import drjit as dr
    import sionna.rt as nv_rt
    from sionna.rt import rcs as nv_rcs_mod

    HAS_SIONNA = True
except ImportError:
    dr = None
    nv_rt = None
    nv_rcs_mod = None
    HAS_SIONNA = False


def time_ms(fn, reps: int, warmup: int = 3, *, sync_drjit: bool = False) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if sync_drjit and dr is not None:
        dr.sync_thread()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    if sync_drjit and dr is not None:
        dr.sync_thread()
    return (time.perf_counter() - start) / reps * 1e3


def run_case(name: str, ours_fn, theirs_fn, reps: int) -> None:
    ours = time_ms(ours_fn, reps)
    if theirs_fn is not None:
        theirs = time_ms(theirs_fn, reps, sync_drjit=True)
        print(f"{name:<38}{theirs:>12.2f}{ours:>14.2f}{theirs / ours:>9.2f}x")
    else:
        print(f"{name:<38}{'n/a':>12}{ours:>14.2f}{'n/a':>10}")


def main() -> None:
    dev = torch.device("cuda:0")
    print(f"{torch.cuda.get_device_name(dev)}, torch {torch.__version__}\n")
    print(f"{'case':<38}{'Sionna ms':>12}{'sionna-rs ms':>14}{'speed-up':>10}")

    # 1. Planar RadioMapSolver on simple_street_canyon
    rs_scene = rs_rt.load_scene(rs_rt.scenes.simple_street_canyon, device=dev)
    rs_scene.tx_array = rs_rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="V", device=dev
    )
    rs_scene.add(rs_rt.Transmitter("tx", position=[-33.0, 11.0, 32.0], device=dev))
    _ = rs_scene.bvh
    rs_rm = rs_rt.RadioMapSolver()

    if HAS_SIONNA:
        nv_scene = nv_rt.load_scene(nv_rt.scene.simple_street_canyon)
        nv_scene.tx_array = nv_rt.PlanarArray(
            num_rows=1, num_cols=1, pattern="iso", polarization="V"
        )
        nv_scene.add(nv_rt.Transmitter("tx", position=[-33.0, 11.0, 32.0]))
        nv_rm = nv_rt.RadioMapSolver()
    else:
        nv_scene = None
        nv_rm = None

    def _nv_rm(n: int):
        rm = nv_rm(
            nv_scene,
            center=[0.0, 0.0, 1.5],
            orientation=[0.0, 0.0, 0.0],
            size=[100.0, 100.0],
            cell_size=(2.0, 2.0),
            samples_per_tx=n,
            max_depth=3,
            specular_reflection=True,
            diffuse_reflection=False,
            refraction=False,
        )
        dr.eval(rm.path_gain)
        return rm

    for n_samples in (100_000, 500_000):
        run_case(
            f"RadioMapSolver ({n_samples // 1000}k rays, depth=3)",
            lambda n=n_samples: rs_rm(
                rs_scene,
                center=[0.0, 0.0, 1.5],
                orientation=[0.0, 0.0, 0.0],
                size=[100.0, 100.0],
                cell_size=(2.0, 2.0),
                samples_per_tx=n,
                max_depth=3,
                specular_reflection=True,
                diffuse_reflection=False,
                refraction=False,
            ),
            (lambda n=n_samples: _nv_rm(n)) if nv_rm else None,
            reps=10,
        )

    # 2. RCSSolver on 5-SP TR 38.901 vehicle sensing target
    rs_rcs_scene = rs_rt.load_scene(device=dev)
    rs_rcs_scene.tx_array = rs_rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="V", device=dev
    )
    rs_rcs_scene.rx_array = rs_rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="V", device=dev
    )
    rs_rcs_scene.add(rs_rt.Transmitter("tx", position=[0.0, 0.0, 10.0], device=dev))
    rs_rcs_scene.add(rs_rt.Receiver("rx", position=[5.0, 0.0, 10.0], device=dev))
    rs_rcs_scene.add(
        rs_rcs_mod.TR38901SensingTarget(
            name="car",
            object_type="vehicle-multi-sp",
            model_type=2,
            position=[30.0, 10.0, 1.0],
            velocity=[10.0, 0.0, 0.0],
            device=dev,
        )
    )
    rs_rcs = rs_rcs_mod.RCSSolver()

    if HAS_SIONNA:
        nv_rcs_scene = nv_rt.load_scene()
        nv_rcs_scene.tx_array = nv_rt.PlanarArray(
            num_rows=1, num_cols=1, pattern="iso", polarization="V"
        )
        nv_rcs_scene.rx_array = nv_rt.PlanarArray(
            num_rows=1, num_cols=1, pattern="iso", polarization="V"
        )
        nv_rcs_scene.add(nv_rt.Transmitter("tx", position=[0.0, 0.0, 10.0]))
        nv_rcs_scene.add(nv_rt.Receiver("rx", position=[5.0, 0.0, 10.0]))
        nv_rcs_scene.add(
            nv_rcs_mod.TR38901SensingTarget(
                name="car",
                object_type="vehicle-multi-sp",
                model_type=2,
                position=[30.0, 10.0, 1.0],
                velocity=[10.0, 0.0, 0.0],
            )
        )
        nv_rcs = nv_rcs_mod.RCSSolver()
    else:
        nv_rcs_scene = None
        nv_rcs = None

    def _nv_rcs():
        p = nv_rcs(nv_rcs_scene, max_depth=1, seed=42)
        dr.eval(p.a, p.tau)
        return p

    run_case(
        "RCSSolver (5-SP vehicle, depth=1)",
        lambda: rs_rcs(rs_rcs_scene, max_depth=1, seed=42),
        _nv_rcs if nv_rcs else None,
        reps=20,
    )


if __name__ == "__main__":
    main()

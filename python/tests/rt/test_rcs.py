"""Tests for `sionna_rs.rt.rcs` (RCS/CPM/TR38901/RCSSolver) against Sionna RT 2.2.1."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from sionna_rs.rt import (
    InteractionType,
    PlanarArray,
    Receiver,
    Scene,
    Transmitter,
    load_scene,
    scenes,
)
from sionna_rs.rt.rcs import (
    ConstantCPM,
    ConstantRCS,
    ConstantRCSSensingTarget,
    RCSSolver,
    ScatteringModel,
    ScatteringPoints,
    SensingTarget,
    TR38901CPM,
    TR38901RCS,
    TR38901SensingTarget,
    get_cpm,
    get_rcs,
    register_cpm,
    register_rcs,
    unregister_cpm,
    unregister_rcs,
)
from sionna_rs.rt.rcs.tr38901 import MODEL_1, MODEL_2, OBJECT_TYPES, get_target_parameters
from sionna_rs.rt.utils.geometry import normalize


def _devices():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda:0")
    return devs


def test_rcs_rejects_per_element_tracing():
    with pytest.raises(NotImplementedError, match="synthetic_array=False"):
        RCSSolver()(Scene(), synthetic_array=False)


def test_constant_rcs_cpm_and_registries():
    k_i = normalize(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, -1.0]], dtype=torch.float32))
    k_s = normalize(torch.tensor([[-1.0, 0.0, 0.0], [0.0, -1.0, 1.0]], dtype=torch.float32))

    rcs = ConstantRCS(sigma=2.5)
    sig = rcs(k_i, k_s, seed=0)
    assert sig.shape == (2,)
    assert torch.allclose(sig, torch.full((2,), 2.5))

    cpm_id = ConstantCPM(xpr_db=None)
    re, im = cpm_id(k_i, k_s, seed=0)
    assert torch.allclose(re, torch.eye(2).expand(2, 2, 2))
    assert torch.allclose(im, torch.zeros(2, 2, 2))

    cpm_0 = ConstantCPM(xpr_db=0.0)
    re0, im0 = cpm_0(k_i, k_s, seed=0)
    # Unitary: W^T W == I
    prod = torch.matmul(re0.transpose(-1, -2), re0)
    assert torch.allclose(prod, torch.eye(2).expand(2, 2, 2), atol=1e-6)
    assert torch.allclose(im0, torch.zeros_like(im0))

    register_rcs("test_custom_rcs", rcs)
    register_cpm("test_custom_cpm", cpm_0)
    assert get_rcs("test_custom_rcs") is rcs
    assert get_cpm("test_custom_cpm") is cpm_0
    unregister_rcs("test_custom_rcs")
    unregister_cpm("test_custom_cpm")


def test_tr38901_rcs_and_cpm_match_sionna_oracle():
    srt_rcs = pytest.importorskip("sionna.rt.rcs")
    mi = pytest.importorskip("mitsuba")

    rng = np.random.default_rng(42)
    k_i_np = rng.normal(size=(16, 3)).astype(np.float32)
    k_i_np /= np.linalg.norm(k_i_np, axis=-1, keepdims=True)
    k_s_np = rng.normal(size=(16, 3)).astype(np.float32)
    k_s_np /= np.linalg.norm(k_s_np, axis=-1, keepdims=True)

    k_i_t = torch.from_numpy(k_i_np)
    k_s_t = torch.from_numpy(k_s_np)
    k_i_mi = mi.Vector3f(k_i_np[:, 0], k_i_np[:, 1], k_i_np[:, 2])
    k_s_mi = mi.Vector3f(k_s_np[:, 0], k_s_np[:, 1], k_s_np[:, 2])

    # Check deterministic Model 1 & Model 2 across all valid (object_type, model_type) pairs
    for obj_type, model_type in [
        ("uav-small-size", MODEL_1),
        ("human", MODEL_1),
        ("human", MODEL_2),
        ("uav-large-size", MODEL_2),
        ("vehicle-single-sp", MODEL_2),
        ("agv-single-sp", MODEL_2),
    ]:
        p = get_target_parameters(obj_type, model_type)
        our_rcs = TR38901RCS(
            p.lobes, k1=p.k1, k2=p.k2, sigma_m_db=p.sigma_m_db,
            sigma_s_std_db=p.sigma_s_db, random_sigma_s=False,
        )
        # Build matching native Sionna target and extract its first scattering point RCS
        ref_target = srt_rcs.TR38901SensingTarget(
            name=f"ref_{obj_type}_{model_type}",
            object_type=obj_type,
            model_type=model_type,
        )
        ref_rcs = ref_target.scattering_model.spst.rcs_callables[0]

        got = our_rcs(k_i_t, k_s_t, seed=7).numpy()
        exp = np.asarray(ref_rcs(k_i_mi, k_s_mi, 7), dtype=np.float32)
        np.testing.assert_allclose(got, exp, rtol=1e-4, atol=1e-5)

        # Random sigma_s reciprocity: swapping k_i <-> k_s gives identical sigma_s_db
        our_rcs.random_sigma_s = True
        s_fwd = our_rcs.sigma_s_db(k_i_t, k_s_t, seed=123)
        s_rev = our_rcs.sigma_s_db(k_s_t, k_i_t, seed=123)
        assert torch.allclose(s_fwd, s_rev, rtol=1e-5, atol=1e-6)

    # Check TR38901CPM deterministic & random_phases/random_xpr reciprocity
    our_cpm = TR38901CPM(xpr_db=13.75, xpr_std_db=7.07, random_phases=True, random_xpr=True)
    re_f, im_f = our_cpm(k_i_t, k_s_t, seed=99)
    re_r, im_r = our_cpm(k_s_t, k_i_t, seed=99)
    # Exchanging directions transposes W
    assert torch.allclose(re_f, re_r.transpose(-1, -2), atol=1e-6)
    assert torch.allclose(im_f, im_r.transpose(-1, -2), atol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_rcs_solver_radar_equation_and_doppler(device: str):
    scene = Scene(device=device)
    scene.frequency = 3.5e9
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")

    tx = Transmitter(name="tx", position=[0.0, 0.0, 5.0])
    rx = Receiver(name="rx", position=[10.0, 0.0, 5.0])
    target = ConstantRCSSensingTarget(
        name="target",
        sigma=4.0,
        xpr_db=None,
        position=[5.0, 12.0, 5.0],
        velocity=[3.0, -2.0, 0.0],
    )
    scene.add([tx, rx, target])

    solver = RCSSolver()
    paths = solver(scene, max_depth=1)

    assert paths.valid.sum().item() == 1
    assert int(paths.interactions[0, 0, 0, 0].item()) == int(InteractionType.SENSING)

    # Analytical bistatic radar range equation:
    # |a|^2 = lambda^2 * sigma / ((4*pi)^3 * d1^2 * d2^2)
    d1 = math.hypot(5.0, 12.0)  # 13.0 m
    d2 = math.hypot(5.0, 12.0)  # 13.0 m
    lam = scene.wavelength
    expected_power = (lam ** 2 * 4.0) / ((4.0 * math.pi) ** 3 * d1 ** 2 * d2 ** 2)
    a_re, a_im = paths.a
    got_power = float((a_re ** 2 + a_im ** 2).sum().item())
    assert math.isclose(got_power, expected_power, rel_tol=1e-4)

    # Analytical Doppler shift: ((k_s - k_i) . v_st) / lambda
    k_i = np.array([5.0, 12.0, 0.0]) / d1
    k_s = np.array([5.0, -12.0, 0.0]) / d2
    v_st = np.array([3.0, -2.0, 0.0])
    expected_doppler = float(np.dot(k_s - k_i, v_st) / lam)
    got_doppler = float(paths.doppler[0, 0, 0].item())
    assert math.isclose(got_doppler, expected_doppler, rel_tol=1e-4, abs_tol=1e-3)


def test_rcs_solver_matches_sionna_oracle_multi_sp():
    srt = pytest.importorskip("sionna.rt")
    srt_rcs = pytest.importorskip("sionna.rt.rcs")

    # Sionna RT oracle scene
    ref_scene = srt.load_scene()
    ref_scene.frequency = 3.5e9
    ref_scene.tx_array = srt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    ref_scene.rx_array = srt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    ref_scene.add(srt.Transmitter(name="tx", position=[0.0, 0.0, 5.0]))
    ref_scene.add(srt.Receiver(name="rx", position=[10.0, 0.0, 5.0]))
    ref_target = srt_rcs.TR38901SensingTarget(
        name="car",
        object_type="vehicle-multi-sp",
        position=[5.0, 20.0, 2.0],
        velocity=[10.0, 0.0, 0.0],
    )
    ref_scene.add(ref_target)
    ref_paths = srt_rcs.RCSSolver()(ref_scene, max_depth=1, seed=42)
    ref_a_re, ref_a_im = ref_paths.a
    ref_total_power = float(np.sum(np.asarray(ref_a_re) ** 2 + np.asarray(ref_a_im) ** 2))
    ref_num_valid = int(np.sum(np.asarray(ref_paths.valid)))

    # sionna_rs scene
    scene = Scene()
    scene.frequency = 3.5e9
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(Transmitter(name="tx", position=[0.0, 0.0, 5.0]))
    scene.add(Receiver(name="rx", position=[10.0, 0.0, 5.0]))
    target = TR38901SensingTarget(
        name="car",
        object_type="vehicle-multi-sp",
        position=[5.0, 20.0, 2.0],
        velocity=[10.0, 0.0, 0.0],
    )
    scene.add(target)
    paths = RCSSolver()(scene, max_depth=1, seed=42)
    a_re, a_im = paths.a
    got_total_power = float((a_re ** 2 + a_im ** 2).sum().item())
    got_num_valid = int(paths.valid.sum().item())

    assert got_num_valid == ref_num_valid == 5
    assert math.isclose(got_total_power, ref_total_power, rel_tol=2e-2)


def test_rcs_solver_multibounce_and_occlusion():
    # Simple reflector scene: 2m x 2m square reflector at z=0
    scene = load_scene(scenes.simple_reflector)
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(Transmitter(name="tx", position=[-0.5, -0.5, 2.0]))
    scene.add(Receiver(name="rx", position=[0.5, -0.5, 2.0]))
    scene.add(
        ConstantRCSSensingTarget(
            name="st", sigma=1.0, position=[0.0, 0.5, 2.0]
        )
    )
    paths = RCSSolver()(scene, max_depth=2, samples_per_sp=20_000, seed=1)
    # Direct TX->SP->RX (depth 1) plus ground-reflected sensing paths (depth 2)
    assert int(paths.valid.sum().item()) >= 3

    # Blocker between TX and target should occlude LoS sensing path
    scene_occ = Scene()
    scene_occ.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene_occ.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene_occ.add(Transmitter(name="tx", position=[0.0, 0.0, 2.0]))
    scene_occ.add(Receiver(name="rx", position=[0.0, 2.0, 2.0]))
    scene_occ.add(ConstantRCSSensingTarget(name="target", sigma=1.0, position=[10.0, 0.0, 2.0]))
    # Large absorber target placed directly in front of target
    scene_occ.add(
        SensingTarget(
            name="blocker",
            scattering_model=ScatteringModel(),
            length=1.0,
            width=10.0,
            height=10.0,
            position=[5.0, 0.0, 2.0],
        )
    )
    paths_occ = RCSSolver()(scene_occ, max_depth=1)
    assert int(paths_occ.valid.sum().item()) == 0


def test_rt_zero_forbidden_imports():
    """Ensure `sionna_rs.rt` has ZERO imports of `sionna`, `mitsuba`, or `drjit`."""
    rt_root = Path(__file__).resolve().parents[2] / "sionna_rs" / "rt"
    forbidden = {"sionna", "mitsuba", "drjit"}
    violations = []
    for py_file in sorted(rt_root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden:
                        violations.append((str(py_file), alias.name))
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in forbidden:
                    violations.append((str(py_file), node.module))
    assert not violations, f"Forbidden imports found in sionna_rs.rt: {violations}"

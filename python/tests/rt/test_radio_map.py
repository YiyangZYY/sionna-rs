"""Tests for `sionna_rs.rt.radio_map_solvers`, verified against Friis and `sionna.rt`."""

import math

import matplotlib
import pytest
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sionna_rs.rt import PlanarArray, Transmitter, load_scene, scenes
from sionna_rs.rt.constants import SPEED_OF_LIGHT
from sionna_rs.rt.radio_map_solvers import MeshRadioMap, PlanarRadioMap, RadioMapSolver

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("option", [{"diffuse_reflection": True}, {"precoding_vec": torch.ones(1)}])
def test_radio_map_rejects_unsupported_propagation(option):
    with pytest.raises(NotImplementedError, match=next(iter(option))):
        RadioMapSolver()(load_scene(scenes.empty), **option)


@pytest.mark.parametrize("device", DEVICES)
def test_planar_radio_map_los_matches_friis_and_sionna(device):
    ref_rt = pytest.importorskip("sionna.rt")

    scene = load_scene(scenes.empty, device=device)
    scene.frequency = 3.5e9
    scene.tx_array = PlanarArray(
        num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="iso", polarization="V",
    )
    scene.add(Transmitter("tx", position=[0.0, 0.0, 10.0], power_dbm=30.0))

    solver = RadioMapSolver()
    rm = solver(
        scene,
        center=[0.0, 0.0, 1.5],
        size=[40.0, 40.0],
        cell_size=(10.0, 10.0),
        max_depth=0,
        los=True,
    )
    assert isinstance(rm, PlanarRadioMap)
    assert rm.path_gain.shape == (1, 4, 4)

    # Exact Friis formula at every cell center
    wl = SPEED_OF_LIGHT / 3.5e9
    dists = torch.linalg.norm(rm.cell_centers - rm.tx_positions[0], dim=-1)
    expected_pg = (wl / (4.0 * math.pi * dists)) ** 2
    torch.testing.assert_close(rm.path_gain[0], expected_pg, rtol=1e-4, atol=1e-12)

    # Compare against native sionna.rt.RadioMapSolver
    ref_scene = ref_rt.load_scene()
    ref_scene.frequency = 3.5e9
    ref_scene.tx_array = ref_rt.PlanarArray(
        num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="iso", polarization="V",
    )
    ref_scene.add(ref_rt.Transmitter("tx", position=[0.0, 0.0, 10.0], power_dbm=30.0))
    ref_rm = ref_rt.RadioMapSolver()(
        ref_scene,
        center=[0.0, 0.0, 1.5],
        orientation=[0.0, 0.0, 0.0],
        size=[40.0, 40.0],
        cell_size=[10.0, 10.0],
        max_depth=0,
        los=True,
        samples_per_tx=10000,
    )
    ref_pg = torch.as_tensor(ref_rm.path_gain.numpy(), dtype=torch.float32)
    torch.testing.assert_close(rm.path_gain.cpu(), ref_pg, rtol=5e-2, atol=1e-10)

    # Derived metrics, sampling, CDF, and plotting
    assert rm.rss.shape == (1, 4, 4)
    assert rm.sinr.shape == (1, 4, 4)
    assert (rm.cell_ind == 0).all()
    vals, cdf = rm.cdf("path_gain")
    assert vals.numel() == 16 and cdf[-1].item() == pytest.approx(1.0)
    pos, idx = rm.sample_positions(5, metric="path_gain")
    assert pos.shape == (1, 5, 3) and idx.shape == (1, 5)
    fig = rm.show(metric="path_gain")
    plt.close(fig)


def test_multiple_tx_elements_warn_about_missing_array_gain():
    scene = load_scene(scenes.empty)
    scene.tx_array = PlanarArray(num_rows=1, num_cols=2, pattern="iso", polarization="V")
    scene.add(Transmitter("tx", position=[0., 0., 5.]))
    with pytest.warns(UserWarning, match="beamforming"):
        RadioMapSolver()(scene, max_depth=0)


@pytest.mark.parametrize("device", DEVICES)
def test_planar_radio_map_with_reflector_and_mesh_map(device):
    scene = load_scene(scenes.simple_reflector, device=device)
    scene.frequency = 3.5e9
    scene.tx_array = PlanarArray(
        num_rows=1, num_cols=1, vertical_spacing=0.5, horizontal_spacing=0.5,
        pattern="iso", polarization="V",
    )
    scene.add(Transmitter("tx", position=[0.0, 0.0, 5.0]))

    rm = RadioMapSolver()(
        scene,
        center=[0.0, 0.0, 2.0],
        size=[10.0, 10.0],
        cell_size=(2.0, 2.0),
        samples_per_tx=10_000,
        max_depth=1,
        los=True,
        specular_reflection=True,
    )
    assert rm.path_gain.shape == (1, 5, 5)
    assert (rm.path_gain > 0.0).all()

    # MeshRadioMap on the reflector object itself
    obj = next(iter(scene.objects.values()))
    with pytest.raises(NotImplementedError, match="max_depth=0"):
        RadioMapSolver()(scene, measurement_surface=obj, max_depth=1)
    mrm = RadioMapSolver()(scene, measurement_surface=obj, max_depth=0, los=True)
    assert isinstance(mrm, MeshRadioMap)
    assert mrm.path_gain.shape == (1, obj.faces.shape[0])

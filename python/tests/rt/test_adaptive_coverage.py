"""Adaptive planar maps against fixed-budget Sionna RT-style radio maps."""

import math

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt


GRID = dict(center=[0., 0., .5], size=[4., 4.], cell_size=[2., 2.])


def _net(device="cpu"):
    net = rt.Network.from_scene(rt.scenes.simple_reflector, device=device)
    net.scene.tx_array = rt.PlanarArray(1, 1, device=device)
    net.add_sites([[0., 0., 1.], [4., 0., 3.], [100., 0., 1.]])
    return net


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_refinement_stops_per_transmitter_and_replays_fixed_maps(device):
    net = _net(device)
    beam = torch.tensor([[1.], [.25], [.7]], device=device)
    options = GRID | dict(precoding_vec=beam, reflection_model="jones", max_depth=1, refraction=False)
    result = net.adaptive_coverage(initial_samples=64, max_samples=1024, rtol=.4, **options)
    assert result.samples_per_tx["site0"] < 1024 and result.converged["site0"]
    assert not result.converged["site2"] and math.isinf(result.relative_change["site2"])
    assert result.launched["site2"] == 64 + 128 + 256 + 512 + 1024
    reference = []
    for i, name in enumerate(net.sectors):
        samples = result.samples_per_tx[name]
        layer = rt.RadioMapSolver()(net.scene, samples_per_tx=samples, **options).rss[i]
        reference.append(layer)
    ordered = torch.stack(reference).sort(dim=0, descending=True)
    torch.testing.assert_close(result.coverage.rss, ordered.values[0], atol=0., rtol=1e-5)
    torch.testing.assert_close(result.coverage.interference, ordered.values[1:].sum(0), atol=0., rtol=1e-5)
    assert torch.equal(result.coverage.cell_ind, ordered.indices[0])
    assert not result.coverage.rss.requires_grad


def test_mixed_refinement_reproducible_across_batches_and_non_power_of_two_limit():
    net = _net()
    net.scene.get("reflector").radio_material.scattering_coefficient = .45
    opts = GRID | dict(initial_samples=32, max_samples=111, rtol=.01, los=False, seed=91,
                       diffuse_reflection=True, transmission=True, max_depth=1)
    a = net.adaptive_coverage(**opts)
    b = net.adaptive_coverage(tx_batch_size=1, **opts)
    assert a.samples_per_tx == b.samples_per_tx
    assert a.launched["site2"] == 32 + 64 + 111
    torch.testing.assert_close(a.coverage.rss, b.coverage.rss, atol=0., rtol=1e-5)
    torch.testing.assert_close(a.coverage.interference, b.coverage.interference, atol=0., rtol=1e-5)


@pytest.mark.parametrize("option", [
    dict(initial_samples=10, max_samples=10), dict(rtol=float("nan")), dict(samples_per_tx=10),
    dict(tx_batch_size=0), dict(max_depth=0), dict(specular_reflection=False, diffraction=True),
])
def test_adaptive_validation(option):
    with pytest.raises(ValueError):
        _net().adaptive_coverage(**option)

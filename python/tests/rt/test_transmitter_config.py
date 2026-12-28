"""Batched site changes extend the device registry in Sionna RT 2.2.1's scene.py."""

import pytest
import torch
from conftest import gpu

import sionna_rs.rt as rt


def test_array_override_is_local_to_a_site():
    scene = rt.Scene()
    scene.tx_array = rt.PlanarArray(1, 1)
    sector = rt.PlanarArray(1, 2)
    first = rt.Transmitter("first", [1., 0., 1.], array=sector)
    last = rt.Transmitter("last", [2., 0., 1.])
    scene.add([first, last])
    assert first.array is sector and last.array is None
    with pytest.raises(TypeError, match="AntennaArray"):
        first.array = torch.ones(2)
    assert first.array is sector
    scene.update_transmitters(arrays=sector)
    assert first.array is last.array is sector
    assert scene.tx_array.num_ant == 1
    scene.update_transmitters("first", arrays=[None])
    assert first.array is None and last.array is sector


def test_thousand_sites_keep_bvh_and_named_references():
    scene = rt.load_scene(rt.scenes.simple_street_canyon)
    bvh = scene.bvh
    rx = rt.Receiver("rx", [0., 0., 1.5])
    scene.add(rx)
    positions = torch.arange(3072).reshape(1024, 3).float()
    scene.set_transmitters(positions, powers_dbm=33., orientations=[1., 0., 0.])
    assert scene.bvh is bvh
    txs = scene.transmitters
    assert list(txs) == [f"tx{i}" for i in range(1024)]
    assert torch.equal(torch.stack([tx.position for tx in txs.values()]), positions)
    a, b = txs["tx7"], txs["tx21"]
    scene.update_transmitters(["tx21", "tx7"], powers_dbm=[25., -torch.inf],
                              velocities=[[4., 0., 1.], [1., 2., 3.]])
    assert scene.transmitters == txs
    assert a.power == 0 and b.power_dbm == 25
    assert torch.equal(b.velocity, torch.tensor([4., 0., 1.]))
    assert a.orientation[0] == 1 and txs["tx0"].power_dbm == 33
    scene.set_transmitters(positions[:3], names=["tx21", "new", "tx7"])
    assert list(scene.transmitters) == ["tx21", "new", "tx7"]
    assert scene.get("tx21") is b and scene.get("tx7") is a
    assert torch.equal(b.position, positions[0])
    assert a.orientation[0] == 0 and a.power_dbm == rt.DEFAULT_TRANSMIT_POWER_DBM
    assert b.velocity.count_nonzero() == 0
    scene.set_transmitters(torch.empty(0, 3))
    assert scene.transmitters == {} and scene.get("rx") is rx
    assert scene.bvh is bvh


def test_nested_overrides_restore_objects_tensors_and_order_on_error():
    scene = rt.load_scene(rt.scenes.simple_reflector)
    bvh = scene.bvh
    panel = rt.PlanarArray(1, 2)
    scene.set_transmitters([[0., 0., 8.], [1., 1., 9.]], names=["a", "b"], arrays=[None, panel])
    before = scene.transmitters
    a, b = before.values()
    original = a.position, a.orientation, a.velocity, a.power_dbm
    with pytest.raises(RuntimeError, match="abort"):
        with scene.temporary_transmitters("a", positions=[9., 2., 8.], arrays=panel) as trial:
            assert trial is scene and trial.get("a") is a
            assert a.array is panel and a.position[0] == 9
            outer_position = a.position
            with scene.temporary_transmitters(names=["new", "a"], positions=torch.zeros(2, 3),
                                              replace=True):
                assert list(scene.transmitters) == ["new", "a"]
                assert a.array is None and a.position[0] == 0
            assert a.position is outer_position and a.array is panel
            assert scene.get("b") is b and b.array is panel
            scene.update_transmitters(powers_dbm=17., orientations=[2., 3., 0.], velocities=[0., 1., 0.])
            assert scene.bvh is bvh
            raise RuntimeError("abort")
    assert list(scene.transmitters.items()) == list(before.items())
    assert a.array is None and b.array is panel
    assert all(x is y for x, y in zip(original, (a.position, a.orientation, a.velocity, a.power_dbm)))
    assert scene.bvh is bvh


@pytest.mark.parametrize("invalid", [
    {"names": ["a", "a"]}, {"names": ["a", ""]}, {"names": ["a", "rx"]},
    {"names": ["a", "missing"]}, {"powers_dbm": [20., torch.inf]},
    {"powers_dbm": [10.]}, {"powers_dbm": torch.ones(2, 1)},
    {"positions": [[1., 0., 1.], [1., torch.nan, 1.]]},
    {"orientations": torch.ones(2, 2)}, {"velocities": torch.ones(2, 3, dtype=torch.bool)},
    {"arrays": [None]}, {"arrays": [None, "invalid"]},
])
def test_invalid_updates_are_atomic(invalid):
    scene = rt.Scene()
    scene.add(rt.Receiver("rx", [1., 0., 1.]))
    scene.set_transmitters(torch.zeros(2, 3), names=["a", "b"])
    before = scene.transmitters
    first = before["a"].position
    with pytest.raises((TypeError, ValueError)):
        scene.update_transmitters(**({"positions": torch.ones(2, 3)} | invalid))
    assert scene.transmitters == before and scene.get("a").position is first


def test_replacement_checks_shape_and_registry_collisions_before_overwriting():
    scene = rt.load_scene(rt.scenes.simple_street_canyon)
    scene.set_transmitters(torch.zeros(1, 3), names="west")
    west = scene.get("west")
    for name in (next(iter(scene.objects)), next(iter(scene.radio_materials))):
        with pytest.raises(ValueError, match="already used"):
            scene.set_transmitters(torch.ones(2, 3), names=["west", name])
    with pytest.raises(ValueError, match="positions"):
        scene.set_transmitters(torch.ones(3))
    with pytest.raises(ValueError, match="names"):
        scene.set_transmitters(torch.ones(2, 3), names=["west"])
    assert scene.transmitters == {"west": west}
    assert west.position.count_nonzero() == 0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_tensor_inputs_keep_gradients_after_context_exit(device):
    scene = rt.Scene(device=device)
    scene.tx_array = rt.PlanarArray(1, 1, device=device)
    positions = torch.tensor([[1., 2., 4.], [-1., 0., 3.]], device=device, requires_grad=True)
    power = torch.tensor(30., device=device, requires_grad=True)
    orientation = torch.zeros(3, device=device, requires_grad=True)
    velocity = torch.ones(2, 3, device=device, requires_grad=True)
    with scene.temporary_transmitters(replace=True, positions=positions, powers_dbm=power):
        scene.update_transmitters(orientations=orientation, velocities=velocity)
        txs = scene.transmitters.values()
        motion = sum((tx.orientation + tx.velocity).sum() for tx in txs)
        coverage = rt.RadioMapSolver()(scene, center=[0., 0., 1.], size=[1., 1.],
                                       cell_size=[1., 1.], max_depth=0)
    assert scene.transmitters == {}
    (motion + coverage.rss.sum()).backward()
    assert positions.grad.device.type == device
    assert torch.isfinite(positions.grad).all() and (positions.grad[:, 2] < 0).all()
    assert power.grad > 0 and torch.isfinite(power.grad)
    assert torch.equal(orientation.grad, torch.full_like(orientation, 2))
    assert torch.equal(velocity.grad, torch.ones_like(velocity))

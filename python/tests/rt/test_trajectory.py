"""Receiver tracks compared with Sionna RT 2.2.1 and static radio maps."""

import pytest
import torch
from conftest import gpu, load

import sionna_rs.rt as rt


def _scene(device="cpu"):
    scene = rt.Scene(device=device)
    data = load("rt/multi_tx.npz")
    scene.frequency = 3.5e9
    scene.tx_array = rt.PlanarArray(1, 1, device=device)
    scene.set_transmitters(data["positions"], powers_dbm=data["powers_dbm"])
    return scene


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_tracks_against_official_three_site_grid(device):
    scene = _scene(device)
    grid = rt.RadioMapSolver()(scene, center=[0., 0., 1.5], size=[24., 16.],
                               cell_size=[4., 4.], max_depth=0)
    # Walk each column as a separate track, one grid row per step.
    reference = torch.from_numpy(load("rt/multi_tx.npz")["rss"]).movedim(0, -1)
    for source in (scene, grid):
        rss = rt.trajectory_rss(source, grid.cell_centers, tx_batch_size=2, point_batch_size=5)
        torch.testing.assert_close(rss.cpu(), reference, rtol=.05, atol=0.)
        torch.testing.assert_close(rss, grid.rss.movedim(0, -1), rtol=1e-6, atol=0.)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_beams_moving_users_and_per_step_powers_keep_gradients(device):
    scene = _scene(device)
    pair = rt.PlanarArray(1, 2, device=device)
    scene.update_transmitters(["tx0", "tx2"], arrays=pair)
    locations = torch.tensor([
        [[1., 2., 1.], [-2., 0., 1.]],
        [[0., 1., 2.], [0., 2., 3.]],
    ], device=device, requires_grad=True)
    powers = torch.tensor([[10., 20., 30.], [31., 22., 13.]], device=device, requires_grad=True)
    beam = torch.tensor([1., 1j], device=device, requires_grad=True)
    beams = {"tx0": beam, "tx1": torch.ones(1), "tx2": torch.tensor([1., 0.])}
    rss = rt.trajectory_rss(scene, locations, powers_dbm=powers, precoding_vec=beams,
                            tx_batch_size=1, point_batch_size=3)
    # Independently solve one cell per user at the actual 3D position.
    expected = []
    for positions, power in zip(locations, powers, strict=True):
        with scene.temporary_transmitters(powers_dbm=power):
            expected.append(torch.stack([
                rt.RadioMapSolver()(scene, center=p, size=[1., 1.], cell_size=[1., 1.],
                                    precoding_vec=beams, max_depth=0).rss[:, 0, 0]
                for p in positions
            ]))
    reference = torch.stack(expected)
    torch.testing.assert_close(rss, reference, rtol=1e-5, atol=1e-14)
    inputs = (powers, locations, beam)
    grads = torch.autograd.grad(rss.sum() * 1e6, inputs)
    ref_grads = torch.autograd.grad(reference.sum() * 1e6, inputs)
    assert (grads[0] > 0).all()
    for actual, expected in zip(grads, ref_grads, strict=True):
        assert actual.abs().max() > 0
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)


def test_occlusion_and_muting_reuse_bvh_without_registering_receivers():
    scene = rt.load_scene(rt.scenes.simple_reflector)
    scene.set_transmitters([[0., 0., 1.]], powers_dbm=30., arrays=rt.PlanarArray(1, 1))
    bvh = scene.bvh
    track = [[[0., 0., .5]], [[0., 0., -.5]], [[0., 0., .5]]]
    rss = rt.trajectory_rss(scene, track, powers_dbm=[[30.], [30.], [-torch.inf]])
    assert rss[0].item() > 0 and not rss[1:].any()
    assert scene.bvh is bvh and not scene.receivers and scene.get("tx0").power_dbm == 30.


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_rotated_map_uses_whole_cells_and_snapshot_power(device):
    scene = _scene(device)
    grid = rt.RadioMapSolver()(scene, center=[15., 1., 2.], size=[5., 3.],
                               orientation=[.9, .4, .2], cell_size=[2., 2.], max_depth=0)
    scene.update_transmitters(powers_dbm=-torch.inf)
    local = grid.center.new_tensor([
        [[-2.8, 1.9, 0.], [-3.2, 1., 0.], [2., 1., .1]],
        [[2.8, -1.9, 0.], [0., 2.1, 0.], [3.2, 0., 0.]],
    ])
    points = local @ grid.to_world.T + grid.center
    sampled = rt.trajectory_rss(grid, points, tx_batch_size=2, point_batch_size=4)
    reference = torch.stack([grid.rss[:, 1, 0], grid.rss[:, 0, 2]])
    torch.testing.assert_close(sampled[:, 0], reference, rtol=1e-6, atol=0.)
    assert not sampled[:, 1:].any()
    powers = points.new_tensor([[30., 20., 10.], [10., 20., 30.]], requires_grad=True)
    updated = rt.trajectory_rss(grid, points, powers_dbm=powers)
    expected = reference / grid.tx_powers * 10 ** ((powers - 30.) / 10.)
    torch.testing.assert_close(updated[:, 0], expected, rtol=1e-6, atol=0.)
    assert (torch.autograd.grad(updated.sum(), powers)[0] > 0).all()


def test_containing_cell_is_half_open_and_retains_reflections():
    scene = rt.load_scene(rt.scenes.simple_reflector)
    scene.set_transmitters([[0., 0., 1.]], arrays=rt.PlanarArray(1, 1))
    grid = rt.RadioMapSolver()(scene, center=[0., 0., .5], size=[1., 1.], cell_size=[.5, .5],
                               max_depth=1, refraction=False, los=False, samples_per_tx=4097)
    tracks = [[[-.5, -.5, .5], [0., 0., .5], [.5, 0., .5], [0., .5, .5]]]
    rss = rt.trajectory_rss(grid, tracks)
    assert (rss[0, :2] > 0).all() and not rss[0, 2:].any()
    torch.testing.assert_close(rss[0, :2, 0], grid.rss[0].diagonal())


def test_trajectory_validation():
    scene = _scene()
    for track in (torch.zeros(1, 3), torch.zeros(0, 2, 3), [[[0., 0., torch.nan]]]):
        with pytest.raises(ValueError, match="positions"):
            rt.trajectory_rss(scene, track)
    points = torch.zeros(2, 1, 3)
    for options in (dict(powers_dbm=torch.zeros(1, 3)), dict(powers_dbm=[1., 1., torch.inf]),
                    dict(point_batch_size=0), dict(tx_batch_size=True)):
        with pytest.raises(ValueError):
            rt.trajectory_rss(scene, points, **options)
    with pytest.raises(TypeError, match="full PlanarRadioMap"):
        rt.trajectory_rss(rt.RadioMapSolver()(scene, max_depth=0, output="coverage"), points)
    with pytest.raises(ValueError, match="precoding_vec"):
        rt.trajectory_rss(rt.RadioMapSolver()(scene, max_depth=0), points, precoding_vec=torch.ones(1))

"""Tests for the discrete and optical channels, `CIRDataset`, and the 38.901 metrics.

Deterministic outputs are compared with Sionna 2.2.1
(`fixtures/phy/channel/discrete_optical_metrics.npz`); random ones by their
statistics.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.channel import (
    DEFAULT_L_MIN,
    BinaryErasureChannel,
    BinaryMemorylessChannel,
    BinarySymmetricChannel,
    BinaryZChannel,
    ChannelModel,
    CIRDataset,
    GenerateOFDMChannel,
)
from sionna_rs.phy.channel.optical import EDFA, SSFM
from sionna_rs.phy.channel.tr38901 import (
    CDL,
    TDL,
    UMa,
    angular_spreads_from_rays,
    delay_spread_from_rays,
    prb_singular_values,
)
from sionna_rs.phy.constants import H, SPEED_OF_LIGHT

F64 = dict(dtype=torch.float64)
C128 = dict(dtype=torch.complex128)


@pytest.fixture(scope="module")
def f():
    return load("phy/channel/discrete_optical_metrics.npz")


# ---------------------------------------------------------------------------
# Discrete channels


@pytest.mark.parametrize("name, make, pb", [
    ("bmc", lambda: BinaryMemorylessChannel(return_llrs=True, llr_max=50.0, **F64), (0.1, 0.3)),
    ("bsc", lambda: BinarySymmetricChannel(return_llrs=True, **F64), 0.2),
    ("z", lambda: BinaryZChannel(return_llrs=True, **F64), 0.25),
    ("bec", lambda: BinaryErasureChannel(return_llrs=True, llr_max=20.0, **F64), 0.3),
])
def test_discrete_llrs_match_sionna(f, name, make, pb):
    """Each received value maps to one LLR, so the sets of LLRs must agree."""
    x = torch.from_numpy(f["discrete_x"])
    channel = make()
    channel._generator = torch.Generator().manual_seed(5)
    llr = channel(x, torch.tensor(pb, **F64))
    expected = np.unique(f[f"{name}_llr"])
    assert np.allclose(np.unique(llr.numpy()), expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_discrete_error_rates(device):
    g = torch.Generator(device=device).manual_seed(0)
    x = (torch.rand(200_000, device=device, generator=g) < 0.5).to(torch.float32)
    zeros, ones = x == 0, x == 1

    y = BinaryMemorylessChannel(generator=g)(x, (0.1, 0.3))
    assert abs(float((y[zeros] != 0).float().mean()) - 0.1) < 0.005
    assert abs(float((y[ones] != 1).float().mean()) - 0.3) < 0.005
    y = BinarySymmetricChannel(generator=g)(x, 0.2)
    assert abs(float((y != x).float().mean()) - 0.2) < 0.005
    y = BinaryZChannel(generator=g)(x, 0.25)
    assert float((y[zeros] != 0).float().sum()) == 0.0
    assert abs(float((y[ones] != 1).float().mean()) - 0.25) < 0.005
    y = BinaryErasureChannel(generator=g)(x, 0.3)
    assert abs(float((y == -1).float().mean()) - 0.3) < 0.005
    assert bool(((y == x) | (y == -1)).all())

    # Bipolar inputs flip sign, and an erasure becomes 0.
    xb = 2 * x - 1
    yb = BinarySymmetricChannel(bipolar_input=True, generator=g)(xb, 0.2)
    assert abs(float((yb != xb).float().mean()) - 0.2) < 0.005
    yb = BinaryErasureChannel(bipolar_input=True, generator=g)(xb, 0.3)
    assert abs(float((yb == 0).float().mean()) - 0.3) < 0.005


def test_discrete_channels_are_differentiable():
    x = torch.tensor([0.0, 1.0, 1.0, 0.0], requires_grad=True)
    pb = torch.tensor(0.2, requires_grad=True)
    y = BinarySymmetricChannel(return_llrs=True, generator=torch.Generator().manual_seed(1))(x, pb)
    y.sum().backward()
    assert x.grad is not None and pb.grad is not None


def test_discrete_channels_check_their_inputs():
    with pytest.raises(ValueError, match="binary"):
        BinarySymmetricChannel()(torch.tensor([0.0, 2.0]), 0.1)
    with pytest.raises(TypeError, match="float"):
        BinarySymmetricChannel(return_llrs=True)(torch.tensor([0, 1]), 0.1)
    with pytest.raises(TypeError, match="signed"):
        BinarySymmetricChannel(bipolar_input=True)(torch.tensor([0, 1], dtype=torch.uint8), 0.1)
    with pytest.raises(ValueError, match="length 2"):
        BinaryMemorylessChannel()(torch.tensor([0.0, 1.0]), torch.tensor([0.1, 0.2, 0.3]))
    with pytest.raises(ValueError, match="llr_max"):
        BinaryMemorylessChannel(llr_max=-1.0)


# ---------------------------------------------------------------------------
# Optical channels


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_ssfm_matches_sionna(f, device):
    x = torch.from_numpy(f["ssfm_input"]).to(device)
    x2 = torch.from_numpy(f["ssfm_input_2pol"]).to(device)
    common = dict(length=40.0, sample_duration=2.0, **C128)
    assert rel(SSFM(n_ssfm=20, **common)(x), f["ssfm_fixed"]) < 1e-12
    assert rel(SSFM(n_ssfm=10, half_window_length=16, alpha=0.0, **common)(x),
               f["ssfm_window"]) < 1e-12
    assert rel(SSFM(n_ssfm=8, with_manakov=True, gamma=2.0, **common)(x2),
               f["ssfm_manakov"]) < 1e-12
    assert rel(SSFM(n_ssfm="adaptive", phase_inc=5e-3, **common)(x), f["ssfm_adaptive"]) < 1e-11
    assert rel(SSFM(n_ssfm=3, with_nonlinearity=False, **common)(x), f["ssfm_linear"]) < 1e-12


def test_ssfm_physics():
    """Dispersion alone keeps energy; attenuation takes exp(-alpha L) of it."""
    x = torch.complex(torch.randn(512, **F64), torch.randn(512, **F64))
    energy = lambda v: float((v.abs() ** 2).sum())  # noqa: E731
    lossless = SSFM(alpha=0.0, n_ssfm=5, **C128)(x)
    assert abs(energy(lossless) / energy(x) - 1.0) < 1e-12
    lossy = SSFM(n_ssfm=5, with_nonlinearity=False, **C128)(x)
    assert abs(energy(lossy) / energy(x) - math.exp(-0.046 * 80.0)) < 1e-12


def test_amplified_ssfm_adds_the_ase_noise():
    """With ideal amplification and no other effect, only noise of power P_ASE is added."""
    g = torch.Generator().manual_seed(2)
    ssfm = SSFM(n_ssfm=4, with_amplification=True, with_dispersion=False,
                with_nonlinearity=False, generator=g, **C128)
    x = torch.zeros(20, 4000, **C128)
    noise_power = float((ssfm(x).abs() ** 2).mean())
    expected = H * 193.55e12 * 0.046 * 80.0 * 1.0 / 1.0 / 1e-12
    assert abs(noise_power / expected - 1.0) < 0.02


def test_edfa(f):
    x = torch.from_numpy(f["ssfm_input"])
    assert rel(EDFA(g=1.0, **C128)(x), f["edfa_unit_gain"]) == 0
    g = torch.Generator().manual_seed(3)
    edfa = EDFA(g=10.0, f=5.0, generator=g, **C128)
    out = edfa(torch.zeros(100_000, **C128))
    n_sp = 5.0 / 2.0 * 10.0 / 9.0
    expected = 2.0 * n_sp * 9.0 * H * 193.55e12 / 1e-12
    assert abs(float((out.abs() ** 2).mean()) / expected - 1.0) < 0.02
    assert rel(edfa(torch.ones(10, **C128) * 1e3).real.mean(), math.sqrt(10.0) * 1e3) < 1e-3
    with pytest.raises(ValueError, match="polarisation"):
        EDFA(with_dual_polarization=True)(torch.zeros(4, 3, **C128))


# ---------------------------------------------------------------------------
# The channel-model interface and CIRDataset


def test_channel_models_share_the_interface():
    for model in (CDL, TDL, UMa, CIRDataset):
        assert issubclass(model, ChannelModel)
    assert DEFAULT_L_MIN == -6
    assert SPEED_OF_LIGHT == 299_792_458.0


def test_cir_dataset_batches_and_restarts():
    num_examples = 5
    shape_a, shape_tau = (1, 2, 1, 1, 3, 4), (1, 1, 3)

    def generator():
        for i in range(num_examples):
            yield (torch.full(shape_a, float(i), **C128), torch.full(shape_tau, float(i), **F64))

    dataset = CIRDataset(generator, 4, 1, 2, 1, 1, 3, 4, dtype=torch.complex128, seed=0)
    seen = []
    for _ in range(5):
        a, tau = dataset()
        assert a.shape == (4, *shape_a) and tau.shape == (4, *shape_tau)
        assert a.dtype == torch.complex128 and tau.dtype == torch.float64
        seen += a[:, 0, 0, 0, 0, 0, 0].real.tolist()
    # Every example comes round again, since the generator restarts.
    assert sorted(set(seen)) == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert seen[:5] != [0.0, 1.0, 2.0, 3.0, 4.0]  # Shuffled.

    dataset.batch_size = 2
    assert dataset(None, None, None)[0].shape[0] == 2


def test_cir_dataset_drives_generate_ofdm_channel():
    from sionna_rs.phy.ofdm import ResourceGrid

    def generator():
        g = torch.Generator().manual_seed(0)
        while True:
            yield (torch.randn(1, 1, 1, 1, 4, 14, generator=g, **F64).to(torch.complex64),
                   torch.rand(1, 1, 4, generator=g) * 1e-6)

    dataset = CIRDataset(generator, 3, 1, 1, 1, 1, 4, 14, seed=1)
    rg = ResourceGrid(num_ofdm_symbols=14, fft_size=32, subcarrier_spacing=30e3)
    assert GenerateOFDMChannel(dataset, rg)(3).shape == (3, 1, 1, 1, 1, 14, 32)


# ---------------------------------------------------------------------------
# 38.901 metrics


def _rays_lsp_scenario(f):
    t = lambda name: torch.from_numpy(f[name])  # noqa: E731
    rays = SimpleNamespace(**{n: t(f"rays_{n}") for n in ("delays", "powers", "aoa", "aod",
                                                          "zoa", "zod")})
    lsp = SimpleNamespace(k_factor=t("k_factor"))
    scenario = SimpleNamespace(**{n: t(f"scenario_{n}") for n in ("los", "los_aoa", "los_aod",
                                                                  "los_zoa", "los_zod")})
    scenario.get_param = lambda name: t("c_ds")
    return rays, lsp, scenario


def test_spreads_from_rays_match_sionna(f):
    rays, lsp, scenario = _rays_lsp_scenario(f)
    serving = torch.tensor([[0, 1, 1]])
    for tag, kwargs in (("", {}), ("_serving", {"serving": serving}),
                        ("_bare", {"include_los_component": False})):
        extra = {"include_subclusters": False} if tag == "_bare" else {}
        assert rel(delay_spread_from_rays(rays, lsp, scenario, **kwargs, **extra),
                   f[f"ds{tag}"]) < 1e-13, tag
        for key, value in angular_spreads_from_rays(rays, lsp, scenario, **kwargs).items():
            assert rel(value, f[f"{key}{tag}"]) < 1e-12, (key, tag)


def test_prb_singular_values_match_sionna(f):
    h, tau = torch.from_numpy(f["prb_h"]), torch.from_numpy(f["prb_tau"])
    assert rel(prb_singular_values(h, tau, 3.5e9, 30e3), f["prb_sv"]) < 1e-12
    assert rel(prb_singular_values(h, tau, 3.5e9, 30e3, prb_index=5), f["prb_sv_index"]) < 1e-12

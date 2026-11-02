"""Tests for `phy/signal` against Sionna 2.2.1 (`fixtures/phy/signal/pulse_shaping.npz`)."""

import numpy as np
import pytest
import torch
from conftest import gpu, load, rel

from sionna_rs.phy.signal import (
    BlackmanWindow,
    CustomFilter,
    CustomWindow,
    Downsampling,
    HammingWindow,
    HannWindow,
    RaisedCosineFilter,
    RootRaisedCosineFilter,
    SincFilter,
    Upsampling,
    convolve,
    empirical_aclr,
    empirical_psd,
    fft,
    ifft,
)

F64 = dict(dtype=torch.float64)
BETAS = (0.0, 0.22, 0.25, 0.5, 1.0)


@pytest.fixture(scope="module")
def f():
    return load("phy/signal/pulse_shaping.npz")


def tensors(f, device, *names):
    return [torch.from_numpy(f[name]).to(device) for name in names]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_convolve_matches_sionna(f, device):
    x = dict(zip(("real", "complex"), tensors(f, device, "x_real", "x_complex")))
    k = dict(zip(("real", "complex"), tensors(f, device, "k_real", "k_complex")))
    for xn in x:
        for kn in k:
            for padding in ("full", "same", "valid"):
                out = convolve(x[xn], k[kn], padding)
                assert out.is_complex() == (xn == "complex" or kn == "complex")
                assert rel(out, f[f"conv_{xn}_{kn}_{padding}"]) < 1e-13, (xn, kn, padding)
            assert rel(convolve(x[xn], k[kn][:3], "same", axis=1),
                       f[f"conv_{xn}_{kn}_axis1"]) < 1e-13


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_transforms_and_spectra_match_sionna(f, device):
    (x,) = tensors(f, device, "x_complex")
    assert rel(fft(x), f["fft"]) < 1e-14
    assert rel(ifft(x, axis=1), f["ifft"]) < 1e-14
    assert rel(ifft(fft(x)), x.cpu().numpy()) < 1e-14
    freqs, psd = empirical_psd(x, oversampling=2.0)
    assert rel(freqs, f["psd_freqs"]) < 1e-15
    assert rel(psd, f["psd"]) < 1e-13
    assert rel(empirical_aclr(x, oversampling=2.0, f_min=-0.4, f_max=0.3), f["aclr"]) < 1e-13


def test_windows_match_sionna(f):
    x_real, x_complex, custom = tensors(f, "cpu", "x_real", "x_complex",
                                        "custom_window_coefficients")
    for name, window in (("hann", HannWindow), ("hamming", HammingWindow),
                         ("blackman", BlackmanWindow)):
        for normalize in (False, True):
            w = window(normalize=normalize, **F64)
            assert rel(w(x_complex), f[f"window_{name}_{normalize}"]) < 1e-14, name
            # The window keeps the length it first saw.
            with pytest.raises(ValueError, match="window length"):
                w(x_complex[..., :10])
    assert rel(CustomWindow(custom, normalize=True, **F64)(x_real), f["window_custom"]) < 1e-14


def test_filter_taps_and_aclr_match_sionna(f):
    for beta in BETAS:
        for name, cls in (("rc", RaisedCosineFilter), ("rrc", RootRaisedCosineFilter)):
            filt = cls(8, 4, beta, **F64)
            assert filt.length == 33
            assert rel(filt.coefficients, f[f"{name}_{beta}_taps"]) < 1e-14, (name, beta)
            assert rel(filt.aclr, f[f"{name}_{beta}_aclr"]) < 1e-12, (name, beta)
    assert rel(SincFilter(5, 3, window="hann", normalize=False, **F64).coefficients,
               f["sinc_taps"]) < 1e-14


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_filtering_matches_sionna(f, device):
    signal, taps = tensors(f, device, "filter_input", "custom_taps")
    rrc = RootRaisedCosineFilter(6, 4, 0.3, window="blackman", **F64)
    for padding in ("full", "same", "valid"):
        assert rel(rrc(signal, padding), f[f"rrc_window_{padding}"]) < 1e-13, padding
    assert rel(rrc.aclr, f["rrc_window_aclr"]) < 1e-12
    sinc = SincFilter(5, 3, window="hann", normalize=False, **F64)
    assert rel(sinc(signal, "same"), f["sinc_out"]) < 1e-13
    custom = CustomFilter(2, taps.cpu(), window="hamming", **F64)
    assert rel(custom(signal, "valid", conjugate=True), f["custom_out"]) < 1e-13


def test_resampling_matches_sionna(f):
    (x,) = tensors(f, "cpu", "x_complex")
    assert rel(Upsampling(3, axis=1)(x), f["upsampled"]) == 0
    assert rel(Downsampling(4, offset=1, num_symbols=7)(x), f["downsampled"]) == 0
    # Downsampling undoes upsampling.
    assert torch.equal(Downsampling(3, axis=1)(Upsampling(3, axis=1)(x)), x)


def test_matched_rrc_pair_is_a_nyquist_pulse():
    """Two root-raised-cosine filters in cascade have almost no ISI at the symbol times."""
    sps = 8
    rrc = RootRaisedCosineFilter(32, sps, 0.35, **F64)
    impulse = torch.zeros(1, 2 * rrc.length, **F64)
    impulse[0, 0] = 1.0
    pulse = rrc(rrc(impulse))[0]
    peak = int(pulse.abs().argmax())
    symbol_samples = pulse[peak % sps::sps] / pulse[peak]
    others = torch.cat([symbol_samples[:peak // sps], symbol_samples[peak // sps + 1:]])
    assert float(others.abs().max()) < 1e-2  # Truncation to 32 symbols leaves a little.


def test_arguments_are_checked():
    with pytest.raises(ValueError, match="padding"):
        convolve(torch.ones(4), torch.ones(2), "circular")
    with pytest.raises(ValueError, match="longer"):
        convolve(torch.ones(2), torch.ones(4))
    with pytest.raises(ValueError, match="beta"):
        RaisedCosineFilter(4, 2, 1.5)
    with pytest.raises(ValueError, match="window"):
        SincFilter(4, 2, window="kaiser")
    with pytest.raises(ValueError, match="odd"):
        CustomFilter(2, np.ones(8))
    with pytest.raises(ValueError, match="same dtype"):
        SincFilter(4, 2, window=HannWindow(dtype=torch.float64))
    with pytest.raises(ValueError, match="set_window"):
        SincFilter(4, 2, window="hann").coefficients = np.ones(5)
    with pytest.raises(ValueError, match="in-band"):
        empirical_aclr(torch.ones(16, dtype=torch.complex64), f_min=0.6, f_max=0.9)
    with pytest.raises(ValueError, match="samples_per_symbol"):
        Upsampling(0)
    with pytest.raises(ValueError, match="offset"):
        Downsampling(2, offset=-1)

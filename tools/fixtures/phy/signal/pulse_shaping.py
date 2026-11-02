"""Test vectors for `phy/signal`, from Sionna 2.2.1.

Writes `fixtures/phy/signal/pulse_shaping.npz` in double precision on CPU:
- `convolve` for real and complex inputs and kernels, in all three paddings,
  along the last and a middle axis; `fft`, `ifft`, `empirical_psd` and
  `empirical_aclr`;
- the Hann, Hamming, Blackman and a custom window, plain and normalised;
- the raised-cosine, root-raised-cosine and sinc taps for several roll-offs
  (including the ones that hit the removable singularities), each filter
  applied to a signal, with and without a window, and its ACLR;
- upsampling and downsampling.

    python tools/fixtures/phy/signal/pulse_shaping.py

(Not `signal.py`, which would shadow the standard library module.)
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.signal import (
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

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "signal"
VERSION = {"sionna_version": np.str_(sionna.__version__)}
P = dict(precision="double")
# Roll-offs: plain values, and 0.25 / 0.5 whose singular taps land on the grid.
BETAS = (0.0, 0.22, 0.25, 0.5, 1.0)


def main():
    sionna.phy.config.device = "cpu"
    g = torch.Generator().manual_seed(0)
    randn = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.float64)  # noqa: E731
    x_real = randn(3, 4, 40)
    x_complex = torch.complex(randn(3, 4, 40), randn(3, 4, 40))
    k_real, k_complex = randn(7), torch.complex(randn(6), randn(6))
    arrays = {"x_real": x_real.numpy(), "x_complex": x_complex.numpy(),
              "k_real": k_real.numpy(), "k_complex": k_complex.numpy()}

    for xn, x in (("real", x_real), ("complex", x_complex)):
        for kn, k in (("real", k_real), ("complex", k_complex)):
            for padding in ("full", "same", "valid"):
                arrays[f"conv_{xn}_{kn}_{padding}"] = convolve(x, k, padding, **P).numpy()
            arrays[f"conv_{xn}_{kn}_axis1"] = convolve(x, k[:3], "same", axis=1, **P).numpy()
    arrays["fft"] = fft(x_complex, **P).numpy()
    arrays["ifft"] = ifft(x_complex, axis=1, **P).numpy()
    freqs, psd = empirical_psd(x_complex, show=False, oversampling=2.0, **P)
    arrays["psd_freqs"], arrays["psd"] = freqs.numpy(), psd.numpy()
    arrays["aclr"] = empirical_aclr(x_complex, oversampling=2.0, f_min=-0.4, f_max=0.3,
                                    **P).numpy()

    custom = randn(40)
    arrays["custom_window_coefficients"] = custom.numpy()
    for name, window in (("hann", HannWindow), ("hamming", HammingWindow),
                         ("blackman", BlackmanWindow)):
        for normalize in (False, True):
            arrays[f"window_{name}_{normalize}"] = window(normalize=normalize, **P)(
                x_complex).numpy()
    arrays["window_custom"] = CustomWindow(custom, normalize=True, **P)(x_real).numpy()

    signal = torch.complex(randn(2, 64), randn(2, 64))
    arrays["filter_input"] = signal.numpy()
    for beta in BETAS:
        for name, cls in (("rc", RaisedCosineFilter), ("rrc", RootRaisedCosineFilter)):
            f = cls(8, 4, beta, **P)
            arrays[f"{name}_{beta}_taps"] = f.coefficients.numpy()
            arrays[f"{name}_{beta}_aclr"] = f.aclr.numpy()
    rrc = RootRaisedCosineFilter(6, 4, 0.3, window="blackman", **P)
    for padding in ("full", "same", "valid"):
        arrays[f"rrc_window_{padding}"] = rrc(signal, padding).numpy()
    arrays["rrc_window_aclr"] = rrc.aclr.numpy()
    sinc = SincFilter(5, 3, window="hann", normalize=False, **P)
    arrays["sinc_taps"] = sinc.coefficients.numpy()
    arrays["sinc_out"] = sinc(signal, "same").numpy()
    taps = torch.complex(randn(9), randn(9))
    arrays["custom_taps"] = taps.numpy()
    custom_filter = CustomFilter(2, taps, window="hamming", **P)
    arrays["custom_out"] = custom_filter(signal, "valid", conjugate=True).numpy()

    arrays["upsampled"] = Upsampling(3, axis=1, **P)(x_complex).numpy()
    arrays["downsampled"] = Downsampling(4, offset=1, num_symbols=7, axis=-1, **P)(
        x_complex).numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "pulse_shaping.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()

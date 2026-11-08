"""Test vectors for `phy/isac/utils`.

Writes `fixtures/phy/isac/utils.npz` in double precision on CPU: steering
vectors of a random 3-D array (cartesian and paired, tensor and number
angles), and the angular-delay-Doppler spectrum of a random channel with
shared and per-device steering banks, in both modes and in each of the
three contraction orders of the paired mode.

    python tools/fixtures/phy/isac/utils.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.isac import angular_delay_doppler_spectrum, steering_vectors

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "isac"
VERSION = {"sionna_version": np.str_(sionna.__version__)}
F64 = dict(dtype=torch.float64)


def main():
    sionna.phy.config.device = "cpu"
    g = torch.Generator().manual_seed(2)
    arrays = {}
    pos = torch.rand(6, 3, generator=g, **F64) * 0.1
    theta = torch.rand(4, generator=g, **F64) * torch.pi
    phi = (torch.rand(5, generator=g, **F64) * 2 - 1) * torch.pi
    theta_p = torch.rand(3, 2, generator=g, **F64) * torch.pi
    phi_p = torch.rand(2, generator=g, **F64) * torch.pi
    arrays.update(pos=pos.numpy(), theta=theta.numpy(), phi=phi.numpy(),
                  theta_p=theta_p.numpy(), phi_p=phi_p.numpy())
    arrays["sv_cartesian"] = steering_vectors(pos, theta, phi, 0.05, precision="double").numpy()
    arrays["sv_paired"] = steering_vectors(pos, theta_p, phi_p, 0.05, mode="paired",
                                           precision="double").numpy()
    arrays["sv_numbers"] = steering_vectors(pos, 0.7, -1.2, 0.03, precision="double").numpy()

    # [batch, num_rx, rx_ant, num_tx, tx_ant, doppler, delay], each order of
    # the paired contraction: many bins, few bins with rx_ant >= tx_ant, and
    # few bins with rx_ant < tx_ant.
    shapes = {"many": (2, 2, 3, 1, 4, 3, 5), "rx": (1, 1, 6, 1, 2, 1, 1),
              "tx": (1, 1, 2, 2, 6, 1, 1)}
    for tag, shape in shapes.items():
        h = torch.complex(torch.randn(shape, generator=g, **F64),
                          torch.randn(shape, generator=g, **F64))
        num_rx, rx_ant, num_tx, tx_ant = shape[1:5]
        rx = torch.complex(torch.randn(num_rx, 7, rx_ant, generator=g, **F64),
                           torch.randn(num_rx, 7, rx_ant, generator=g, **F64))
        tx = torch.complex(torch.randn(7, tx_ant, generator=g, **F64),
                           torch.randn(7, tx_ant, generator=g, **F64))
        arrays.update({f"{tag}_h": h.numpy(), f"{tag}_rx": rx.numpy(), f"{tag}_tx": tx.numpy()})
        arrays[f"{tag}_paired"] = angular_delay_doppler_spectrum(h, rx, tx).numpy()
        arrays[f"{tag}_paired_one"] = angular_delay_doppler_spectrum(h, rx[:, :1], tx).numpy()
        arrays[f"{tag}_cartesian"] = angular_delay_doppler_spectrum(
            h, rx[:, :3], tx[:4], mode="cartesian").numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "utils.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays, {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()

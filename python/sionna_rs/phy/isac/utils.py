"""Steering vectors and the angular-delay-Doppler spectrum for sensing.

Follows `sionna/phy/isac/utils.py` in Sionna 2.2.1 (kind a, plain PyTorch).

The steering vector of an array with antennas at `p_m` towards zenith
`theta` and azimuth `phi` is

```text
    a_m = exp(j 2 pi / lambda  r(theta, phi) . p_m) / sqrt(M),
    r = (sin theta cos phi, sin theta sin phi, cos theta),
```

and the spectrum of a delay-Doppler channel `H` at a pair of directions is
the power after beamforming both ends towards them, `|a_rx^H H a_tx^*|^2`
(in both cases the steering vectors are conjugated).
"""

import math

import torch
from torch import Tensor

__all__ = ["steering_vectors", "angular_delay_doppler_spectrum"]


def steering_vectors(positions: Tensor, theta, phi, wavelength, *, mode: str = "cartesian",
                     dtype: torch.dtype = torch.float32) -> Tensor:
    """Unit-norm steering vectors of the array `positions` (`[num_ant, 3]`, m).

    :param theta: zenith angles [rad] in `[0, pi]`.
    :param phi: azimuth angles [rad].
    :param wavelength: [m], a positive scalar.
    :param mode: `"cartesian"`: every `theta` (scalar or 1-D) with every
        `phi`, `[num_theta, num_phi, num_ant]`; `"paired"`: `theta` and `phi`
        broadcast together, `[*shape, num_ant]`.
    :param dtype: the real dtype to compute in; the output is its complex type.
    """
    if not isinstance(positions, Tensor):
        raise TypeError("`positions` must be a torch.Tensor.")
    if positions.dim() != 2 or positions.shape[-1] != 3:
        raise ValueError("`positions` must have shape [num_ant, 3].")
    if positions.shape[0] == 0:
        raise ValueError("`positions` must contain at least one antenna.")
    if positions.is_complex():
        raise TypeError("`positions` must be real-valued.")
    for value, name in ((theta, "theta"), (phi, "phi"), (wavelength, "wavelength")):
        if isinstance(value, Tensor) and value.is_complex():
            raise TypeError(f"`{name}` must be real-valued.")
    if mode not in ("paired", "cartesian"):
        raise ValueError("mode must be 'paired' or 'cartesian'.")
    dev = positions.device
    positions = positions.to(dtype)
    # A tensor keeps its dtype for the range check; a number takes `dtype`.
    theta = torch.as_tensor(theta, dtype=theta.dtype if isinstance(theta, Tensor) else dtype,
                            device=dev)
    phi = torch.as_tensor(phi, dtype=dtype, device=dev)
    wavelength = torch.as_tensor(wavelength, dtype=dtype, device=dev)
    if theta.numel() == 0 or phi.numel() == 0:
        raise ValueError("`theta` and `phi` must not be empty.")
    if wavelength.dim() != 0:
        raise ValueError("`wavelength` must be scalar.")
    if not bool(torch.isfinite(wavelength) & (wavelength > 0)):
        raise ValueError("`wavelength` must be finite and strictly positive.")
    if not bool((torch.isfinite(theta) & (theta >= 0) & (theta <= math.pi)).all()):
        raise ValueError("`theta` must contain finite values in [0, pi].")
    theta = theta.to(dtype)
    if not bool(torch.isfinite(phi).all()):
        raise ValueError("`phi` must contain only finite values.")

    if mode == "paired":
        try:
            theta, phi = torch.broadcast_tensors(theta, phi)
        except RuntimeError as err:
            raise ValueError("`theta` and `phi` must have broadcast-compatible shapes in "
                             "paired mode.") from err
    else:
        if theta.dim() > 1 or phi.dim() > 1:
            raise ValueError("`theta` and `phi` must be scalar or one-dimensional in "
                             "cartesian mode.")
        theta, phi = theta.reshape(-1, 1), phi.reshape(1, -1)

    direction = torch.stack([torch.sin(theta) * torch.cos(phi),
                             torch.sin(theta) * torch.sin(phi),
                             torch.cos(theta) * torch.ones_like(phi)], dim=-1)
    phase = 2 * math.pi / wavelength * torch.einsum("...c,mc->...m", direction, positions)
    a = torch.exp(torch.complex(torch.zeros_like(phase), phase))
    return a / torch.sqrt(torch.as_tensor(positions.shape[0], dtype=dtype, device=dev))


def angular_delay_doppler_spectrum(h_dd: Tensor, rx_steering_vectors: Tensor,
                                   tx_steering_vectors: Tensor, *, mode: str = "paired") -> Tensor:
    """The power of `h_dd` beamformed towards pairs of directions.

    :param h_dd: `[..., num_rx, num_rx_ant, num_tx, num_tx_ant, num_doppler,
        num_delay]`, complex.
    :param rx_steering_vectors, tx_steering_vectors: `[num_directions,
        num_ant]` shared by every device, or `[num_devices, num_directions,
        num_ant]`.
    :param mode: `"paired"`: direction d at the receiver with direction d at
        the transmitter (or one side has a single direction), giving
        `[..., num_rx, num_tx, num_directions, num_doppler, num_delay]`;
        `"cartesian"`: every pair, `[..., num_rx, num_rx_dir, num_tx,
        num_tx_dir, num_doppler, num_delay]`.
    """
    if not isinstance(h_dd, Tensor):
        raise TypeError("`h_dd` must be a torch.Tensor.")
    if h_dd.dim() < 6:
        raise ValueError("`h_dd` must have shape [..., num_rx, num_rx_ant, num_tx, num_tx_ant, "
                         "num_doppler_bins, num_delay_bins].")
    if not h_dd.is_complex():
        raise TypeError("`h_dd` must be complex-valued.")
    for value, name in ((rx_steering_vectors, "rx_steering_vectors"),
                        (tx_steering_vectors, "tx_steering_vectors")):
        if not isinstance(value, Tensor):
            raise TypeError(f"`{name}` must be a torch.Tensor.")
    if mode not in ("paired", "cartesian"):
        raise ValueError("mode must be 'paired' or 'cartesian'.")
    num_rx, num_rx_ant, num_tx, num_tx_ant = h_dd.shape[-6:-2]
    dtype = torch.promote_types(torch.promote_types(h_dd.dtype, rx_steering_vectors.dtype),
                                tx_steering_vectors.dtype)
    h_dd = h_dd.to(dtype)
    rx = _steering_bank(rx_steering_vectors, num_rx, num_rx_ant, "rx_steering_vectors", dtype,
                        h_dd.device).conj()
    tx = _steering_bank(tx_steering_vectors, num_tx, num_tx_ant, "tx_steering_vectors", dtype,
                        h_dd.device).conj()

    if mode == "cartesian":
        out = torch.einsum("rim,...rmtnql,tjn->...ritjql", rx, h_dd, tx)
        return out.abs().square()
    num_rx_dir, num_tx_dir = rx.shape[1], tx.shape[1]
    if num_rx_dir != num_tx_dir and 1 not in (num_rx_dir, num_tx_dir):
        raise ValueError("In paired mode, the RX and TX direction counts must match or one of "
                         "them must be one.")
    num_dir = max(num_rx_dir, num_tx_dir)
    rx = rx.expand(num_rx, num_dir, num_rx_ant)
    tx = tx.expand(num_tx, num_dir, num_tx_ant)
    # The same sum, in the order that keeps the intermediate smallest.
    num_bins = math.prod(h_dd.shape[:-6]) * math.prod(h_dd.shape[-2:])
    if num_bins >= max(num_rx_ant, num_tx_ant):
        pairs = torch.einsum("rdm,tdn->rtdmn", rx, tx)
        out = torch.einsum("rtdmn,...rmtnql->...rtdql", pairs, h_dd)
    elif num_rx_ant >= num_tx_ant:
        projected = torch.einsum("rdm,...rmtnql->...rtdnql", rx, h_dd)
        out = torch.einsum("...rtdnql,tdn->...rtdql", projected, tx)
    else:
        projected = torch.einsum("...rmtnql,tdn->...rtdmql", h_dd, tx)
        out = torch.einsum("rdm,...rtdmql->...rtdql", rx, projected)
    return out.abs().square()


def _steering_bank(vectors: Tensor, num_devices: int, num_ant: int, name: str,
                   dtype: torch.dtype, device: torch.device) -> Tensor:
    """`vectors` as `[num_devices, num_directions, num_ant]`."""
    if vectors.dim() == 2:
        if vectors.shape[-1] != num_ant:
            raise ValueError(f"`{name}` must have {num_ant} antenna coefficients.")
        vectors = vectors.unsqueeze(0).expand(num_devices, -1, -1)
    elif vectors.dim() == 3:
        if vectors.shape[0] != num_devices or vectors.shape[-1] != num_ant:
            raise ValueError(f"`{name}` must have shape [{num_devices}, num_directions, "
                             f"{num_ant}].")
    else:
        raise ValueError(f"`{name}` must have shape [num_directions, num_ant] or "
                         "[num_devices, num_directions, num_ant].")
    if vectors.shape[1] == 0:
        raise ValueError(f"`{name}` must contain at least one direction.")
    return vectors.to(dtype=dtype, device=device)

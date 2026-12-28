"""Synthetic transmit-array weighting for LoS radio maps.

Follows RadioMapSolver._synthetic_array_weighting in Sionna RT 2.2.1's
`sionna/rt/radio_map_solvers/radio_map_solver.py`. Positions are expressed
in wavelengths and ports are grouped by polarization.
"""

import torch
from torch import Tensor

from sionna_rs.rt.antenna_pattern import IsoPattern
from sionna_rs.rt.constants import PI
from sionna_rs.rt.utils.geometry import rotation_matrix, theta_phi_from_unit_vec
from sionna_rs.rt.utils.misc import _complex_dtype_for


def precoding_weights(scene, precoding_vec) -> Tensor:
    """Return co-located complex weights with shape [num_tx, num_tx_ant]."""
    if isinstance(precoding_vec, (tuple, list)):
        if len(precoding_vec) != 2:
            raise ValueError("precoding_vec must contain a real and an imaginary component")
        real, imag = precoding_vec
        if not all(isinstance(t, Tensor) and t.is_floating_point() for t in (real, imag)):
            raise TypeError("precoding_vec components must be real floating-point tensors")
        if real.shape != imag.shape:
            raise ValueError("precoding_vec components must have the same shape")
        weights = torch.complex(real.to(device=scene.device, dtype=scene.dtype),
                                imag.to(device=scene.device, dtype=scene.dtype))
    elif isinstance(precoding_vec, Tensor) and (
        precoding_vec.is_complex() or precoding_vec.is_floating_point()
    ):
        weights = precoding_vec.to(device=scene.device, dtype=_complex_dtype_for(scene.dtype))
    else:
        raise TypeError("precoding_vec must be a floating-point or complex tensor or a (real, imag) pair")

    num_tx = len(scene.transmitters)
    num_ant = scene.tx_array.num_ant
    if weights.shape not in ((num_ant,), (num_tx, num_ant)):
        raise ValueError(f"precoding_vec must have shape [{num_ant}] or [{num_tx}, {num_ant}]")
    if not torch.isfinite(weights).all():
        raise ValueError("precoding_vec must be finite")
    return weights.expand(num_tx, num_ant)


def precoded_gain(tx_array, tx_list, dirs: Tensor, weights: Tensor) -> Tensor:
    """Power gain per TX and cell for world-frame unit directions [T, C, 3]."""
    # Rotate the propagation directions into each transmitter's local basis.
    angles = torch.stack([tx.orientation.to(dirs) for tx in tx_list])
    local = torch.bmm(dirs, rotation_matrix(angles))
    positions = tx_array.normalized_positions.to(dirs)
    patterns = tx_array.antenna_pattern.patterns
    ports = weights.reshape(len(tx_list), len(patterns), tx_array.array_size)
    # Array response exp(+j 2 pi d.k). Sionna uses h^T p without conjugation.
    phase = 2.0 * PI * (local @ positions.T)
    steering = torch.complex(phase.cos(), phase.sin())
    fields = torch.bmm(steering, ports.transpose(1, 2))  # [T, C, num_patterns]
    if isinstance(tx_array.antenna_pattern, IsoPattern) and len(patterns) == 1:
        return fields[..., 0].abs().square()

    # Sum both components coherently before measuring the field power.
    # The local-to-world polarization transform preserves this norm.
    theta, phi = theta_phi_from_unit_vec(local)
    e_theta = torch.zeros_like(fields[..., 0])
    e_phi = torch.zeros_like(e_theta)
    for i, pattern in enumerate(patterns):
        c_theta, c_phi = pattern(theta, phi)
        e_theta = e_theta + c_theta * fields[..., i]
        e_phi = e_phi + c_phi * fields[..., i]
    return e_theta.abs().square() + e_phi.abs().square()

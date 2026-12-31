"""Synthetic transmit-array weighting for ray-traced radio maps.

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


def default_beam(scene, array) -> Tensor | None:
    """Sionna RT's equal in-phase weights, normalized over all polarization ports."""
    count = array.num_ant
    if count == 0:
        raise ValueError("The default precoding_vec needs at least one TX port")
    if count == 1:
        # A single unit-weight port has exactly the element's power pattern.
        return None
    return torch.full((count,), count ** -0.5, dtype=_complex_dtype_for(scene.dtype),
                      device=scene.device)


def _complex_weights(scene, precoding_vec) -> Tensor:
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

    return weights


def precoding_weights(scene, precoding_vec, arrays) -> Tensor:
    """One shared beam or one rectangular tensor in original scene order."""
    counts = {array.num_ant for array in arrays}
    if len(counts) != 1:
        raise ValueError("For different port counts, pass precoding_vec as a mapping by TX name")
    num_ant, = counts
    num_tx = len(arrays)
    weights = _complex_weights(scene, precoding_vec)
    if weights.shape not in ((num_ant,), (num_tx, num_ant)):
        raise ValueError(f"precoding_vec must have shape [{num_ant}] or [{num_tx}, {num_ant}]")
    if not torch.isfinite(weights).all():
        raise ValueError("precoding_vec must be finite")
    return weights.expand(num_tx, num_ant)


def named_weights(scene, precoding_vec, transmitters, array) -> Tensor:
    """Stack the port vectors for one array group in its local order."""
    rows = []
    for tx in transmitters:
        row = _complex_weights(scene, precoding_vec[tx.name])
        if row.shape != (array.num_ant,):
            raise ValueError(f"precoding_vec for {tx.name!r} must have shape [{array.num_ant}]")
        rows.append(row)
    weights = torch.stack(rows)
    if not torch.isfinite(weights).all():
        raise ValueError("precoding_vec must be finite")
    return weights


def array_weights(tx_array, local: Tensor, weights: Tensor) -> Tensor:
    """Complex weight per polarization and local departure [T, rays, patterns]."""
    positions = tx_array.normalized_positions.to(local)
    ports = weights.reshape(len(local), -1, tx_array.array_size)
    # Array response exp(+j 2 pi d.k). Sionna uses h^T p without conjugation.
    phase = 2.0 * PI * (local @ positions.T)
    steering = torch.complex(phase.cos(), phase.sin())
    return torch.bmm(steering, ports.transpose(1, 2))


def tx_rotations(tx_list, like: Tensor) -> Tensor:
    """One rotation per site, reused across all direction tiles in a batch."""
    return rotation_matrix(torch.stack([tx.orientation.to(like) for tx in tx_list]))


def precoded_gain(tx_array, rotations: Tensor, dirs: Tensor, weights: Tensor) -> Tensor:
    """Power gain per TX and cell for world-frame unit directions [T, C, 3]."""
    # CUDA dispatches a singleton bmm to a different GEMM kernel. Its rounding
    # can break an exact tie between a full batch and a one-site tail shard.
    if dirs.is_cuda and len(dirs) == 1:
        local = torch.bmm(dirs.expand(2, -1, -1), rotations.expand(2, -1, -1))[:1]
    else:
        local = torch.bmm(dirs, rotations)
    patterns = tx_array.antenna_pattern.patterns
    fields = array_weights(tx_array, local, weights)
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


def element_gain(
    antenna_pattern,
    to_world: Tensor | None,
    k_world: Tensor,
) -> Tensor:
    """Evaluate polarization-averaged scalar antenna power gain `mean(|c_theta|^2 + |c_phi|^2)`."""
    if isinstance(antenna_pattern, IsoPattern):
        return torch.ones(k_world.shape[:-1], dtype=k_world.dtype, device=k_world.device)
    k_local = (
        k_world
        if to_world is None
        else torch.matmul(to_world.transpose(-1, -2), k_world.unsqueeze(-1)).squeeze(-1)
    )
    theta, phi = theta_phi_from_unit_vec(k_local)
    patterns = antenna_pattern.patterns
    gain = torch.zeros(k_world.shape[:-1], dtype=k_world.dtype, device=k_world.device)
    for pat in patterns:
        c_th, c_ph = pat(theta, phi)
        gain = gain + (c_th.real ** 2 + c_th.imag ** 2 + c_ph.real ** 2 + c_ph.imag ** 2)
    return gain / float(len(patterns))

"""Lambertian field transfer from Sionna RT 2.2.1 radio_material.py for inference."""

import math

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import aligned, block_rows, raw

HAS_CUDA_LAMBERTIAN = _native.HAS_CUDA and hasattr(_native.rt.radio_map_solvers, "lambertian_field")


@torch.library.custom_op("sionna_rs::rt_lambertian_field", mutates_args=())
def lambertian_field(
    incident: Tensor, outgoing: Tensor, normals: Tensor, field: Tensor, reflected: Tensor,
    scattering: Tensor, xpd: Tensor, *, solid_angle: float,
) -> Tensor:
    """Rotate and scale one real Jones field per ray and TX polarization."""
    if field.ndim != 3 or field.shape[1] != 4 or field.shape[2] not in (1, 2):
        raise ValueError("Expected field shape [rays, 4, 1 or 2]")
    if not math.isfinite(solid_angle) or solid_angle < 0:
        raise ValueError("Expected a finite nonnegative solid angle")
    n, _, ports = field.shape
    inputs = incident, outgoing, normals, field, reflected, scattering, xpd
    shapes = (n, 3), (n, 3), (n, 3), field.shape, field.shape, (n,), (n, 2, 2)
    for tensor, shape in zip(inputs, shapes, strict=True):
        if tensor.shape != shape or tensor.device != field.device or tensor.layout != torch.strided:
            raise ValueError(f"Expected a strided tensor of shape {shape} on {field.device}")
        if tensor.dtype != torch.float32:
            raise TypeError("Expected float32 inputs")
    output = field.new_empty((n + (-n % block_rows(field)), 4, ports))
    if n:
        buffers = [aligned(t.resolve_neg()) for t in inputs]
        _native.rt.radio_map_solvers.lambertian_field(
            output.data_ptr(), [t.data_ptr() for t in buffers], n, ports, solid_angle, *raw(field),
        )
    return output[:n]


@lambertian_field.register_fake
def _(incident, outgoing, normals, field, reflected, scattering, xpd, *, solid_angle):
    return field.new_empty(field.shape)

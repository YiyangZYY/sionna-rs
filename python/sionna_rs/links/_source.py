"""Source bits and the Philox seed for the coded QAM and OFDM links."""

import torch
from torch import Tensor


def draw_bits(batch_size: int, k: int, seed: int | None, offset: int,
              device: torch.device) -> tuple[Tensor, int]:
    """Use a fresh seed per Monte Carlo batch unless the caller supplies one."""
    if seed is None:
        # The PyTorch op takes a signed integer. Draw 63 bits on the host
        # to follow torch.manual_seed() without synchronizing a GPU.
        seed = int(torch.empty((), dtype=torch.int64, device="cpu").random_())
    g = torch.Generator(device=device).manual_seed(int(seed) + int(offset))
    u = torch.randint(0, 2, (batch_size, k), generator=g, dtype=torch.float32, device=device)
    return u, seed

"""Test vectors for `phy/utils/tensors`, from Sionna 2.2.1.

Writes `fixtures/phy/utils/tensors.npz` on CPU: the deterministic helpers
applied to a small random tensor. `random_tensor_from_values` is random and
is tested by its behaviour instead.

    python tools/fixtures/phy/utils/tensors.py
"""

from pathlib import Path

import numpy as np
import sionna
import torch
from sionna.phy.utils import (
    diag_part_axis,
    enumerate_indices,
    expand_to_rank,
    find_true_position,
    flatten_dims,
    flatten_last_dims,
    flatten_multi_index,
    gather_from_batched_indices,
    insert_dims,
    split_dim,
)

OUT = Path(__file__).parents[4] / "fixtures" / "phy" / "utils"
VERSION = {"sionna_version": np.str_(sionna.__version__)}


def main():
    sionna.phy.config.device = "cpu"
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 3, 4, 5, generator=g, dtype=torch.float64)
    indices = torch.stack([torch.randint(0, n, (6,), generator=g) for n in x.shape], dim=-1)
    mask = torch.rand(4, 3, 7, generator=g) < 0.2
    arrays = {
        "x": x.numpy(), "indices": indices.numpy(), "mask": mask.numpy(),
        "expand_to_rank": expand_to_rank(x, 6, axis=1).numpy(),
        "flatten_dims": flatten_dims(x, 2, 1).numpy(),
        "flatten_last_dims": flatten_last_dims(x, 3).numpy(),
        "insert_dims": insert_dims(x, 2, axis=-2).numpy(),
        "split_dim": split_dim(flatten_last_dims(x, 2), [5, 4], 2).numpy(),
        "diag_part_axis": diag_part_axis(x[:, :, :3, :3], axis=-2, offset=1).numpy(),
        "flatten_multi_index": flatten_multi_index(indices, list(x.shape)).numpy(),
        "gather_from_batched_indices": gather_from_batched_indices(x, indices).numpy(),
        "enumerate_indices": enumerate_indices([2, 3, 2]).numpy(),
        "find_first": find_true_position(mask, side="first", axis=1).numpy(),
        "find_last": find_true_position(mask, side="last", axis=-1).numpy(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "tensors.npz"
    np.savez_compressed(path, **VERSION, **arrays)
    print(f"wrote {path}: {len(arrays)} arrays")


if __name__ == "__main__":
    main()

"""PUSCH codebook precoding for 5G NR.

Follows `sionna/phy/nr/pusch_precoder.py` in Sionna 2.2.1 (kind a, plain PyTorch).
"""

import numpy as np
import torch
from torch import Tensor, nn

__all__ = ["PUSCHPrecoder"]


class PUSCHPrecoder(nn.Module):
    """Applies per-transmitter precoding matrices `[num_antenna_ports, num_layers]`
    to resource grids `[batch, num_tx, num_layers, num_symbols, num_subcarriers]`."""

    def __init__(
        self,
        precoding_matrices: list[np.ndarray | Tensor],
        dtype: torch.dtype = torch.complex64,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if not precoding_matrices:
            raise ValueError("precoding_matrices must not be empty")
        shape = precoding_matrices[0].shape
        for w in precoding_matrices:
            if w.shape != shape:
                raise ValueError("All precoding matrices must have the same shape")
        stacked = np.stack([np.asarray(w) for w in precoding_matrices], axis=0)
        self.register_buffer("_w", torch.tensor(stacked, dtype=dtype, device=device))

    def forward(self, inputs: Tensor) -> Tensor:
        _, num_tx, num_layers, _, _ = inputs.shape
        if num_tx != self._w.shape[0]:
            raise ValueError(
                f"Input has {num_tx} transmitters but precoding configured for {self._w.shape[0]}"
            )
        if num_layers != self._w.shape[2]:
            raise ValueError(
                f"Precoding matrices expect {self._w.shape[2]} layers, got {num_layers}"
            )
        w = self._w.to(dtype=inputs.dtype, device=inputs.device)
        # [B, num_tx, num_layers, S, F] -> [B, S, F, num_tx, num_layers, 1]
        x = inputs.permute(0, 3, 4, 1, 2).unsqueeze(-1)
        # [B, S, F, num_tx, num_antenna_ports]
        z = torch.matmul(w, x).squeeze(-1)
        return z.permute(0, 3, 4, 1, 2)

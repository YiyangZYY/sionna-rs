"""5G NR MIMO layer mapping and demapping.

Follows `sionna/phy/nr/layer_mapping.py` in Sionna 2.2.1 (kind a, plain PyTorch)
and 3GPP TS 38.211 Sections 6.3.1.3 and 7.3.1.3.
"""

from typing import Union

import torch
from torch import Tensor, nn

__all__ = ["LayerMapper", "LayerDemapper"]


class LayerMapper(nn.Module):
    """Map modulated symbol stream(s) onto MIMO layers (3GPP TS 38.211 6.3.1.3 / 7.3.1.3)."""

    def __init__(self, num_layers: int = 1, verbose: bool = False) -> None:
        super().__init__()
        if not isinstance(verbose, bool):
            raise TypeError("verbose must be bool")
        self._verbose = verbose
        if num_layers not in range(1, 9):
            raise ValueError("num_layers must be between 1 and 8")
        self._num_layers = num_layers

        if num_layers < 5:
            self._num_codewords = 1
            self._num_layers0 = num_layers
            self._num_layers1 = 0
        else:
            self._num_codewords = 2
            self._num_layers0, self._num_layers1 = {
                5: (2, 3),
                6: (3, 3),
                7: (3, 4),
                8: (4, 4),
            }[num_layers]

        if self._verbose:
            print(f"Number of layers: {self._num_layers}")

    @property
    def num_codewords(self) -> int:
        return self._num_codewords

    @property
    def num_layers(self) -> int:
        return self._num_layers

    @property
    def num_layers0(self) -> int:
        return self._num_layers0

    @property
    def num_layers1(self) -> int:
        return self._num_layers1

    def forward(self, inputs: Union[Tensor, list[Tensor]]) -> Tensor:
        if self._num_codewords == 1:
            if not isinstance(inputs, Tensor):
                raise ValueError("Single input tensor expected for num_layers < 5")
            s = inputs.shape[-1]
            if s % self._num_layers != 0:
                raise ValueError("Last dimension must be a multiple of num_layers")
            y = inputs.reshape(*inputs.shape[:-1], s // self._num_layers, self._num_layers)
        else:
            if not isinstance(inputs, (list, tuple)) or len(inputs) != 2:
                raise ValueError("List of two input streams expected for num_layers >= 5")
            x0, x1 = inputs
            s0, s1 = x0.shape[-1], x1.shape[-1]
            if s0 % self._num_layers0 != 0 or s1 % self._num_layers1 != 0:
                raise ValueError("Stream lengths must be multiples of their layer counts")
            if s0 // self._num_layers0 != s1 // self._num_layers1:
                raise ValueError("Dual codeword streams must have the same symbols per layer")
            y0 = x0.reshape(*x0.shape[:-1], s0 // self._num_layers0, self._num_layers0)
            y1 = x1.reshape(*x1.shape[:-1], s1 // self._num_layers1, self._num_layers1)
            y = torch.cat([y0, y1], dim=-1)
        return y.swapaxes(-1, -2)


class LayerDemapper(nn.Module):
    """Inverse of `LayerMapper` operating on LLR sequences grouped by modulation order."""

    def __init__(self, layer_mapper: LayerMapper, num_bits_per_symbol: int = 1) -> None:
        super().__init__()
        if not isinstance(layer_mapper, LayerMapper):
            raise TypeError("layer_mapper must be LayerMapper")
        if int(num_bits_per_symbol) != num_bits_per_symbol or num_bits_per_symbol < 1:
            raise ValueError("num_bits_per_symbol must be a positive int")
        self._mapper = layer_mapper
        self._num_bits_per_symbol = int(num_bits_per_symbol)

    def forward(self, inputs: Tensor) -> Union[Tensor, list[Tensor]]:
        if inputs.shape[-2] != self._mapper.num_layers:
            raise ValueError(
                f"Expected inputs.shape[-2] == {self._mapper.num_layers}, got {inputs.shape[-2]}"
            )
        s = inputs.shape[-1]
        if s % self._num_bits_per_symbol != 0:
            raise ValueError("Last dimension must be a multiple of num_bits_per_symbol")
        x = inputs.reshape(*inputs.shape[:-1], s // self._num_bits_per_symbol, self._num_bits_per_symbol)
        x = x.swapaxes(-2, -3)
        lead = x.shape[:-3]
        if self._mapper.num_codewords == 1:
            return x.reshape(*lead, -1)
        y0 = x[..., :self._mapper.num_layers0, :].reshape(*lead, -1)
        y1 = x[..., self._mapper.num_layers0:, :].reshape(*lead, -1)
        return [y0, y1]

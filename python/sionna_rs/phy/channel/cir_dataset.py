"""A channel model that reads channel impulse responses from a generator.

Follows `CIRDataset` in Sionna 2.2.1's `sionna/phy/channel/cir_dataset.py`
(kind py). It turns any Python generator of `(a, tau)` examples, for instance
one reading ray-traced or measured channels from disk, into a `ChannelModel`.
The examples go through a small shuffle buffer and are stacked into batches;
the generator is restarted whenever it runs out, so the dataset never ends.

Unlike Sionna, the shuffle takes a `seed` instead of a global RNG.
"""

import random
from collections.abc import Callable, Iterator

import torch
from torch import Tensor
from torch.utils.data import DataLoader, IterableDataset

from sionna_rs.phy.channel.channel_model import ChannelModel

__all__ = ["CIRDataset"]


class _ShuffledForever(IterableDataset):
    """Shuffles the generator's examples in chunks of `buffer_size`, forever."""

    def __init__(self, cir_generator: Callable[[], Iterator], buffer_size: int, seed):
        super().__init__()
        self._cir_generator = cir_generator
        self._buffer_size = buffer_size
        self._rng = random.Random(seed)

    def __iter__(self):
        buffer = []
        while True:
            for item in self._cir_generator():
                buffer.append(item)
                if len(buffer) >= self._buffer_size:
                    self._rng.shuffle(buffer)
                    while buffer:
                        yield buffer.pop()
            self._rng.shuffle(buffer)
            while buffer:
                yield buffer.pop()


def _stack(batch: list) -> tuple[Tensor, Tensor]:
    a, tau = zip(*batch)
    return (torch.stack([torch.as_tensor(x) for x in a]),
            torch.stack([torch.as_tensor(x) for x in tau]))


class CIRDataset(ChannelModel):
    """Batches of `(a, tau)` from `cir_generator`.

    :param cir_generator: a callable returning an iterator of single examples,
        `a` `[num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, num_time_steps]`
        and `tau` `[num_rx, num_tx, num_paths]`.
    :param batch_size: examples per call.
    :param num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, num_time_steps:
        the example dimensions, for code that asks the model for them.
    :param dtype: complex dtype of `a`; `tau` takes the matching real dtype.
    :param seed: seed of the shuffle buffer.
    """

    def __init__(self, cir_generator: Callable[[], Iterator], batch_size: int, num_rx: int,
                 num_rx_ant: int, num_tx: int, num_tx_ant: int, num_paths: int,
                 num_time_steps: int, dtype: torch.dtype = torch.complex64,
                 device: torch.device | str | None = None, seed=None):
        super().__init__()
        self.num_rx, self.num_rx_ant = num_rx, num_rx_ant
        self.num_tx, self.num_tx_ant = num_tx, num_tx_ant
        self.num_paths, self.num_time_steps = num_paths, num_time_steps
        self._cdtype = dtype
        self._device = device
        self._dataset = _ShuffledForever(cir_generator, buffer_size=32, seed=seed)
        self.batch_size = batch_size

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @batch_size.setter
    def batch_size(self, value: int) -> None:
        self._batch_size = value
        self._batches = iter(DataLoader(self._dataset, batch_size=value, collate_fn=_stack))

    def forward(self, batch_size: int | None = None, num_time_steps: int | None = None,
                sampling_frequency: float | None = None) -> tuple[Tensor, Tensor]:
        """The next batch; the arguments are ignored, the dataset fixes them."""
        a, tau = next(self._batches)
        return (a.to(self._cdtype).to(self._device),
                tau.to(self._cdtype.to_real()).to(self._device))

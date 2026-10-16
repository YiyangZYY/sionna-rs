"""Stream management for multi-cell MIMO networks.

Follows `StreamManagement` in Sionna 2.2.1's `sionna/phy/mimo/stream_management.py`
(kind py, pure NumPy).
"""

import numpy as np

__all__ = ["StreamManagement"]


class StreamManagement:
    """Tracks which transmitter sends which stream to which receiver.

    :param rx_tx_association: binary array `[num_rx, num_tx]` where entry
        `(i, j) == 1` means receiver `i` receives streams from transmitter `j`.
        All row sums must be equal and all column sums must be equal.
    :param num_streams_per_tx: streams transmitted by each transmitter; must be
        divisible by the number of receivers associated with each transmitter.
    """

    def __init__(self, rx_tx_association: np.ndarray, num_streams_per_tx: int):
        self._num_streams_per_tx = int(num_streams_per_tx)
        self.rx_tx_association = rx_tx_association

    @property
    def rx_tx_association(self) -> np.ndarray:
        return self._rx_tx_association

    @property
    def num_rx(self) -> int:
        return self._num_rx

    @property
    def num_tx(self) -> int:
        return self._num_tx

    @property
    def num_streams_per_tx(self) -> int:
        return self._num_streams_per_tx

    @property
    def num_streams_per_rx(self) -> int:
        return int(self.num_tx * self.num_streams_per_tx // self.num_rx)

    @property
    def num_interfering_streams_per_rx(self) -> int:
        return int(self.num_tx * self.num_streams_per_tx - self.num_streams_per_rx)

    @property
    def num_tx_per_rx(self) -> int:
        return self._num_tx_per_rx

    @property
    def num_rx_per_tx(self) -> int:
        return self._num_rx_per_tx

    @property
    def precoding_ind(self) -> np.ndarray:
        return self._precoding_ind

    @property
    def stream_association(self) -> np.ndarray:
        return self._stream_association

    @property
    def detection_desired_ind(self) -> np.ndarray:
        return self._detection_desired_ind

    @property
    def detection_undesired_ind(self) -> np.ndarray:
        return self._detection_undesired_ind

    @property
    def tx_stream_ids(self) -> np.ndarray:
        return self._tx_stream_ids

    @property
    def rx_stream_ids(self) -> np.ndarray:
        return self._rx_stream_ids

    @property
    def stream_ind(self) -> np.ndarray:
        return self._stream_ind

    @rx_tx_association.setter
    def rx_tx_association(self, rx_tx_association: np.ndarray) -> None:
        assoc = np.asarray(rx_tx_association, dtype=np.int32)
        if assoc.ndim != 2 or not np.all((assoc == 0) | (assoc == 1)):
            raise ValueError("`rx_tx_association` must be a 2D binary array.")

        self._num_rx, self._num_tx = assoc.shape
        num_tx_per_rx = np.sum(assoc, axis=1)
        if num_tx_per_rx.min() != num_tx_per_rx.max():
            raise ValueError(
                "Each receiver needs to be associated with the same number of transmitters."
            )
        self._num_tx_per_rx = int(num_tx_per_rx[0])

        num_rx_per_tx = np.sum(assoc, axis=0)
        if num_rx_per_tx.min() != num_rx_per_tx.max():
            raise ValueError(
                "Each transmitter needs to be associated with the same number of receivers."
            )
        self._num_rx_per_tx = int(num_rx_per_tx[0])
        if self._num_rx_per_tx == 0:
            raise ValueError("Each transmitter must be associated with at least one receiver.")
        if self._num_streams_per_tx % self._num_rx_per_tx != 0:
            raise ValueError(
                "`num_streams_per_tx` must be divisible by the number of receivers per transmitter."
            )

        num_streams_per_link = self._num_streams_per_tx // self._num_rx_per_tx
        self._rx_tx_association = assoc

        self._precoding_ind = np.zeros((self._num_tx, self._num_rx_per_tx), dtype=np.int32)
        for i in range(self._num_tx):
            self._precoding_ind[i, :] = np.where(assoc[:, i])[0]

        stream_assoc = np.zeros((self._num_rx, self._num_tx, self._num_streams_per_tx),
                                dtype=np.int32)
        for j in range(self._num_tx):
            c = 0
            for i in range(self._num_rx):
                if assoc[i, j]:
                    stream_assoc[i, j, c:c + num_streams_per_link] = 1
                    c += num_streams_per_link
        self._stream_association = stream_assoc

        flat_assoc = stream_assoc.reshape(-1)
        self._detection_desired_ind = np.where(flat_assoc == 1)[0]
        self._detection_undesired_ind = np.where(flat_assoc == 0)[0]

        self._tx_stream_ids = np.arange(self._num_tx * self._num_streams_per_tx).reshape(
            self._num_tx, self._num_streams_per_tx
        )

        rx_stream_ids = np.zeros((self._num_rx, self.num_streams_per_rx), dtype=np.int32)
        for i in range(self._num_rx):
            ids: list[int] = []
            for j in range(self._num_tx):
                if assoc[i, j]:
                    local = np.where(stream_assoc[i, j])[0] + j * self._num_streams_per_tx
                    ids.extend(local.tolist())
            rx_stream_ids[i, :] = ids
        self._rx_stream_ids = rx_stream_ids
        self._stream_ind = np.argsort(rx_stream_ids.reshape(-1))

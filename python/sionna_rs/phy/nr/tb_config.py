"""5G NR transport block configuration.

Follows `sionna/phy/nr/tb_config.py` in Sionna 2.2.1 (kind a, plain Python)
and 3GPP TS 38.214.
"""

from typing import Any

from sionna_rs.phy.nr.config import Config
from sionna_rs.phy.nr.utils import decode_mcs_index

__all__ = ["TBConfig"]


class TBConfig(Config):
    """Configuration of a 5G NR transport block (3GPP TS 38.214)."""

    def __init__(
        self,
        channel_type: str = "PUSCH",
        n_id: int | None = None,
        mcs_table: int = 1,
        mcs_index: int = 14,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._name = "TB Configuration"
        self.channel_type = channel_type
        self.n_id = n_id
        self.mcs_table = mcs_table
        self.mcs_index = mcs_index
        self.check_config()

    @property
    def channel_type(self) -> str:
        self._ifndef("channel_type", "PUSCH")
        return self._channel_type

    @channel_type.setter
    def channel_type(self, value: str) -> None:
        if value not in ("PUSCH", "PDSCH"):
            raise ValueError("channel_type must be 'PUSCH' or 'PDSCH'")
        self._channel_type = value

    @property
    def n_id(self) -> int | None:
        self._ifndef("n_id", None)
        return self._n_id

    @n_id.setter
    def n_id(self, value: int | None) -> None:
        if value is not None:
            if not isinstance(value, int) or value not in range(1024):
                raise ValueError("n_id must be int in [0, 1023] or None")
        self._n_id = value

    @property
    def mcs_table(self) -> int:
        self._ifndef("mcs_table", 1)
        return self._mcs_table

    @mcs_table.setter
    def mcs_table(self, value: int) -> None:
        if value not in (1, 2, 3, 4):
            raise ValueError("mcs_table must be in {1, 2, 3, 4}")
        self._mcs_table = value

    @property
    def mcs_index(self) -> int:
        self._ifndef("mcs_index", 14)
        return self._mcs_index

    @mcs_index.setter
    def mcs_index(self, value: int) -> None:
        if value not in range(29):
            raise ValueError("mcs_index must be in [0, 28]")
        self._mcs_index = value

    @property
    def num_bits_per_symbol(self) -> int:
        mod_order, _ = decode_mcs_index(
            self.mcs_index,
            table_index=self.mcs_table,
            is_pusch=(self.channel_type == "PUSCH"),
            transform_precoding=False,
            pi2bpsk=False,
            check_index_validity=True,
        )
        return int(mod_order.item())

    @property
    def target_coderate(self) -> float:
        _, coderate = decode_mcs_index(
            self.mcs_index,
            table_index=self.mcs_table,
            is_pusch=(self.channel_type == "PUSCH"),
            transform_precoding=False,
            pi2bpsk=False,
            check_index_validity=True,
        )
        return float(coderate.item())

    @property
    def tb_scaling(self) -> float:
        return 1.0

    def check_config(self) -> None:
        # Validate MCS index against the selected table.
        _ = self.num_bits_per_symbol

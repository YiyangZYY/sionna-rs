"""5G NR PUSCH DMRS configuration.

Follows `sionna/phy/nr/pusch_dmrs_config.py` in Sionna 2.2.1 (kind a, plain Python)
and 3GPP TS 38.211 Section 6.4.1.1.
"""

from typing import Any

import numpy as np

from sionna_rs.phy.nr.config import Config

__all__ = ["PUSCHDMRSConfig"]


class PUSCHDMRSConfig(Config):
    """Configuration of 5G NR PUSCH demodulation reference signals (DMRS)."""

    def __init__(
        self,
        config_type: int = 1,
        length: int = 1,
        additional_position: int = 0,
        dmrs_port_set: list[int] | None = None,
        n_id: tuple[int, int] | list[int] | None = None,
        n_scid: int = 0,
        num_cdm_groups_without_data: int = 2,
        type_a_position: int = 2,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._name = "PUSCH DMRS Configuration"
        self.config_type = config_type
        self.length = length
        self.additional_position = additional_position
        self.dmrs_port_set = [] if dmrs_port_set is None else dmrs_port_set
        self.n_id = n_id
        self.n_scid = n_scid
        self.num_cdm_groups_without_data = num_cdm_groups_without_data
        self.type_a_position = type_a_position
        self.check_config()

    @property
    def config_type(self) -> int:
        self._ifndef("config_type", 1)
        return self._config_type

    @config_type.setter
    def config_type(self, value: int) -> None:
        if value not in (1, 2):
            raise ValueError("config_type must be 1 or 2")
        self._config_type = value

    @property
    def length(self) -> int:
        self._ifndef("length", 1)
        return self._length

    @length.setter
    def length(self, value: int) -> None:
        if value not in (1, 2):
            raise ValueError("length must be 1 or 2")
        self._length = value

    @property
    def additional_position(self) -> int:
        self._ifndef("additional_position", 0)
        return self._additional_position

    @additional_position.setter
    def additional_position(self, value: int) -> None:
        if value not in (0, 1, 2, 3):
            raise ValueError("additional_position must be in {0, 1, 2, 3}")
        self._additional_position = value

    @property
    def type_a_position(self) -> int:
        self._ifndef("type_a_position", 2)
        return self._type_a_position

    @type_a_position.setter
    def type_a_position(self, value: int) -> None:
        if value not in (2, 3):
            raise ValueError("type_a_position must be 2 or 3")
        self._type_a_position = value

    @property
    def n_id(self) -> tuple[int, int] | None:
        self._ifndef("n_id", None)
        return self._n_id

    @n_id.setter
    def n_id(self, value: tuple[int, int] | list[int] | None) -> None:
        if value is not None:
            if len(value) != 2:
                raise ValueError("n_id must be a 2-element tuple/list or None")
            for v in value:
                if v not in range(65536):
                    raise ValueError("Each element of n_id must be in [0, 65535]")
            value = (int(value[0]), int(value[1]))
        self._n_id = value

    @property
    def n_scid(self) -> int:
        self._ifndef("n_scid", 0)
        return self._n_scid

    @n_scid.setter
    def n_scid(self, value: int) -> None:
        if value not in (0, 1):
            raise ValueError("n_scid must be 0 or 1")
        self._n_scid = value

    @property
    def num_cdm_groups_without_data(self) -> int:
        self._ifndef("num_cdm_groups_without_data", 2)
        return self._num_cdm_groups_without_data

    @num_cdm_groups_without_data.setter
    def num_cdm_groups_without_data(self, value: int) -> None:
        if value not in (1, 2, 3):
            raise ValueError("num_cdm_groups_without_data must be 1, 2, or 3")
        self._num_cdm_groups_without_data = value

    @property
    def dmrs_port_set(self) -> list[int]:
        self._ifndef("dmrs_port_set", [])
        return self._dmrs_port_set

    @dmrs_port_set.setter
    def dmrs_port_set(self, value: list[int] | tuple[int, ...]) -> None:
        ports = list(value)
        if len(ports) != len(set(ports)):
            raise ValueError("dmrs_port_set elements must be unique")
        for p in ports:
            if p not in range(12):
                raise ValueError("dmrs_port_set elements must be in [0, 11]")
        self._dmrs_port_set = ports

    @property
    def allowed_dmrs_ports(self) -> list[int]:
        if self.config_type == 1:
            return list(range(4)) if self.length == 1 else list(range(8))
        return list(range(6)) if self.length == 1 else list(range(12))

    @property
    def cdm_groups(self) -> list[int]:
        if self.config_type == 1:
            table = [0, 0, 1, 1, 0, 0, 1, 1]
        else:
            table = [0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2]
        return [table[p] for p in self.dmrs_port_set]

    @property
    def deltas(self) -> list[int]:
        if self.config_type == 1:
            table = [0, 0, 1, 1, 0, 0, 1, 1]
        else:
            table = [0, 0, 2, 2, 4, 4, 0, 0, 2, 2, 4, 4]
        return [table[p] for p in self.dmrs_port_set]

    @property
    def w_f(self) -> np.ndarray:
        """Frequency-domain OCC matrix `[2, num_ports]` (38.211 Tables 6.4.1.1.3-1/2)."""
        if self.config_type == 1:
            table = np.array([
                [+1, +1, +1, +1, +1, +1, +1, +1],
                [+1, -1, +1, -1, +1, -1, +1, -1],
            ])
        else:
            table = np.array([
                [+1, +1, +1, +1, +1, +1, +1, +1, +1, +1, +1, +1],
                [+1, -1, +1, -1, +1, -1, +1, -1, +1, -1, +1, -1],
            ])
        return table[:, self.dmrs_port_set]

    @property
    def w_t(self) -> np.ndarray:
        """Time-domain OCC matrix `[2, num_ports]` (38.211 Tables 6.4.1.1.3-1/2)."""
        if self.config_type == 1:
            table = np.array([
                [+1, +1, +1, +1, +1, +1, +1, +1],
                [+1, +1, +1, +1, -1, -1, -1, -1],
            ])
        else:
            table = np.array([
                [+1, +1, +1, +1, +1, +1, +1, +1, +1, +1, +1, +1],
                [+1, +1, +1, +1, +1, +1, -1, -1, -1, -1, -1, -1],
            ])
        return table[:, self.dmrs_port_set]

    @property
    def beta(self) -> float:
        """DMRS power scaling factor (38.214 Table 6.2.2-1)."""
        if self.config_type == 1:
            return {1: 1.0, 2: float(np.sqrt(2.0))}[self.num_cdm_groups_without_data]
        return {1: 1.0, 2: float(np.sqrt(2.0)), 3: float(np.sqrt(3.0))}[
            self.num_cdm_groups_without_data
        ]

    def check_config(self) -> None:
        if self.config_type == 1 and self.num_cdm_groups_without_data not in (1, 2):
            raise ValueError(
                "For config_type=1, num_cdm_groups_without_data must be 1 or 2"
            )
        if self.length == 2 and self.additional_position > 1:
            raise ValueError("For length=2, additional_position must be 0 or 1")
        allowed = self.allowed_dmrs_ports
        for p in self.dmrs_port_set:
            if p not in allowed:
                raise ValueError(
                    f"DMRS port {p} is not allowed for config_type={self.config_type}, "
                    f"length={self.length}"
                )
        for g in self.cdm_groups:
            if g >= self.num_cdm_groups_without_data:
                raise ValueError(
                    f"DMRS CDM group {g} exceeds num_cdm_groups_without_data="
                    f"{self.num_cdm_groups_without_data}"
                )

"""5G NR carrier configuration.

Follows `sionna/phy/nr/carrier_config.py` in Sionna 2.2.1 (kind a, plain Python)
and 3GPP TS 38.211 Section 4.
"""

from typing import Any

from sionna_rs.phy.nr.config import Config

__all__ = ["CarrierConfig"]


class CarrierConfig(Config):
    """Configuration of a 5G NR carrier (3GPP TS 38.211 Section 4)."""

    def __init__(
        self,
        n_cell_id: int = 1,
        cyclic_prefix: str = "normal",
        subcarrier_spacing: int = 15,
        n_size_grid: int = 4,
        n_start_grid: int = 0,
        slot_number: int = 0,
        frame_number: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._name = "Carrier Configuration"
        self.n_cell_id = n_cell_id
        self.cyclic_prefix = cyclic_prefix
        self.subcarrier_spacing = subcarrier_spacing
        self.n_size_grid = n_size_grid
        self.n_start_grid = n_start_grid
        self.slot_number = slot_number
        self.frame_number = frame_number
        self.check_config()

    @property
    def n_cell_id(self) -> int:
        self._ifndef("n_cell_id", 1)
        return self._n_cell_id

    @n_cell_id.setter
    def n_cell_id(self, value: int) -> None:
        if value not in range(1008):
            raise ValueError("n_cell_id must be in the range from 0 to 1007")
        self._n_cell_id = value

    @property
    def cyclic_prefix(self) -> str:
        self._ifndef("cyclic_prefix", "normal")
        return self._cyclic_prefix

    @cyclic_prefix.setter
    def cyclic_prefix(self, value: str) -> None:
        if value not in ("normal", "extended"):
            raise ValueError("cyclic_prefix must be 'normal' or 'extended'")
        self._cyclic_prefix = value

    @property
    def subcarrier_spacing(self) -> int:
        self._ifndef("subcarrier_spacing", 15)
        return self._subcarrier_spacing

    @subcarrier_spacing.setter
    def subcarrier_spacing(self, value: int) -> None:
        if value not in (15, 30, 60, 120, 240):
            raise ValueError("subcarrier_spacing must be in {15, 30, 60, 120, 240}")
        self._subcarrier_spacing = value

    @property
    def n_size_grid(self) -> int:
        self._ifndef("n_size_grid", 4)
        return self._n_size_grid

    @n_size_grid.setter
    def n_size_grid(self, value: int) -> None:
        if value not in range(1, 276):
            raise ValueError("n_size_grid must be in the range from 1 to 275")
        self._n_size_grid = value

    @property
    def n_start_grid(self) -> int:
        self._ifndef("n_start_grid", 0)
        return self._n_start_grid

    @n_start_grid.setter
    def n_start_grid(self, value: int) -> None:
        if value not in range(2200):
            raise ValueError("n_start_grid must be in the range from 0 to 2199")
        self._n_start_grid = value

    @property
    def slot_number(self) -> int:
        self._ifndef("slot_number", 0)
        return self._slot_number

    @slot_number.setter
    def slot_number(self, value: int) -> None:
        if value not in range(self.num_slots_per_frame):
            raise ValueError(
                f"slot_number must be in the range from 0 to {self.num_slots_per_frame - 1}"
            )
        self._slot_number = value

    @property
    def frame_number(self) -> int:
        self._ifndef("frame_number", 0)
        return self._frame_number

    @frame_number.setter
    def frame_number(self, value: int) -> None:
        if value not in range(1024):
            raise ValueError("frame_number must be in the range from 0 to 1023")
        self._frame_number = value

    @property
    def num_symbols_per_slot(self) -> int:
        return 14 if self.cyclic_prefix == "normal" else 12

    @property
    def num_slots_per_subframe(self) -> int:
        return {15: 1, 30: 2, 60: 4, 120: 8, 240: 16}[self.subcarrier_spacing]

    @property
    def num_slots_per_frame(self) -> int:
        return 10 * self.num_slots_per_subframe

    @property
    def mu(self) -> int:
        return {15: 0, 30: 1, 60: 2, 120: 3, 240: 4}[self.subcarrier_spacing]

    @property
    def frame_duration(self) -> float:
        return 10e-3

    @property
    def sub_frame_duration(self) -> float:
        return 1e-3

    @property
    def t_c(self) -> float:
        return 1.0 / (480e3 * 4096)

    @property
    def t_s(self) -> float:
        return 1.0 / (15e3 * 2048)

    @property
    def kappa(self) -> float:
        return 64.0

    @property
    def cyclic_prefix_length(self) -> float:
        if self.cyclic_prefix == "extended":
            cp = 512.0 * self.kappa * 2 ** (-self.mu)
        else:
            cp = 144.0 * self.kappa * 2 ** (-self.mu)
            if self.slot_number in (0, 7 * 2**self.mu):
                cp += 16.0 * self.kappa
        return cp * self.t_c

    def check_config(self) -> None:
        if self.cyclic_prefix == "extended" and self.subcarrier_spacing != 60:
            raise ValueError("Extended cyclic prefix only valid for 60 kHz subcarrier spacing")
        if self.slot_number >= self.num_slots_per_frame:
            raise ValueError(
                f"slot_number must be in [0, {self.num_slots_per_frame - 1}] for "
                f"subcarrier_spacing={self.subcarrier_spacing}"
            )

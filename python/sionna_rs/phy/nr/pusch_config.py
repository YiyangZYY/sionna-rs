"""5G NR PUSCH configuration, DMRS grids, and codebook precoding matrices.

Follows `sionna/phy/nr/pusch_config.py` in Sionna 2.2.1 (kind a, plain Python/NumPy)
and 3GPP TS 38.211 Sections 6.3.1.5 and 6.4.1.1.
"""

from typing import Any

import numpy as np

from sionna_rs.phy.nr.carrier_config import CarrierConfig
from sionna_rs.phy.nr.config import Config
from sionna_rs.phy.nr.pusch_dmrs_config import PUSCHDMRSConfig
from sionna_rs.phy.nr.tb_config import TBConfig
from sionna_rs.phy.nr.utils import calculate_tb_size, generate_prng_seq

__all__ = ["PUSCHConfig", "check_pusch_configs"]


class PUSCHConfig(Config):
    """Configuration of a 5G NR PUSCH transmission."""

    def __init__(
        self,
        carrier_config: CarrierConfig | None = None,
        pusch_dmrs_config: PUSCHDMRSConfig | None = None,
        tb_config: TBConfig | None = None,
        n_size_bwp: int | None = None,
        n_start_bwp: int = 0,
        num_layers: int = 1,
        num_antenna_ports: int = 1,
        mapping_type: str = "A",
        symbol_allocation: tuple[int, int] | list[int] = (0, 14),
        n_rnti: int = 1,
        precoding: str = "non-codebook",
        transform_precoding: bool = False,
        tpmi: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._name = "PUSCH Configuration"
        self.carrier = CarrierConfig() if carrier_config is None else carrier_config
        self.dmrs = PUSCHDMRSConfig() if pusch_dmrs_config is None else pusch_dmrs_config
        self.tb = TBConfig(channel_type="PUSCH") if tb_config is None else tb_config
        self.n_size_bwp = n_size_bwp
        self.n_start_bwp = n_start_bwp
        self.num_layers = num_layers
        self.num_antenna_ports = num_antenna_ports
        self.mapping_type = mapping_type
        self.symbol_allocation = list(symbol_allocation)
        self.n_rnti = n_rnti
        self.precoding = precoding
        self.transform_precoding = transform_precoding
        self.tpmi = tpmi
        self.check_config()

    @property
    def carrier(self) -> CarrierConfig:
        self._ifndef("carrier", CarrierConfig())
        return self._carrier

    @carrier.setter
    def carrier(self, value: CarrierConfig) -> None:
        if not isinstance(value, CarrierConfig):
            raise TypeError("carrier must be an instance of CarrierConfig")
        self._carrier = value

    @property
    def dmrs(self) -> PUSCHDMRSConfig:
        self._ifndef("dmrs", PUSCHDMRSConfig())
        return self._dmrs

    @dmrs.setter
    def dmrs(self, value: PUSCHDMRSConfig) -> None:
        if not isinstance(value, PUSCHDMRSConfig):
            raise TypeError("dmrs must be an instance of PUSCHDMRSConfig")
        self._dmrs = value

    @property
    def tb(self) -> TBConfig:
        self._ifndef("tb", TBConfig(channel_type="PUSCH"))
        return self._tb

    @tb.setter
    def tb(self, value: TBConfig) -> None:
        if not isinstance(value, TBConfig):
            raise TypeError("tb must be an instance of TBConfig")
        self._tb = value

    @property
    def n_size_bwp(self) -> int | None:
        self._ifndef("n_size_bwp", None)
        return self._n_size_bwp

    @n_size_bwp.setter
    def n_size_bwp(self, value: int | None) -> None:
        if value is not None:
            if value not in range(1, self.carrier.n_size_grid + 1):
                raise ValueError("n_size_bwp must be in [1, carrier.n_size_grid]")
        self._n_size_bwp = value

    @property
    def n_start_bwp(self) -> int:
        self._ifndef("n_start_bwp", 0)
        return self._n_start_bwp

    @n_start_bwp.setter
    def n_start_bwp(self, value: int) -> None:
        if value not in range(2474):
            raise ValueError("n_start_bwp must be in [0, 2473]")
        self._n_start_bwp = value

    @property
    def num_layers(self) -> int:
        self._ifndef("num_layers", 1)
        return self._num_layers

    @num_layers.setter
    def num_layers(self, value: int) -> None:
        if value not in (1, 2, 3, 4):
            raise ValueError("num_layers must be in {1, 2, 3, 4}")
        self._num_layers = value

    @property
    def num_antenna_ports(self) -> int:
        self._ifndef("num_antenna_ports", 1)
        return self._num_antenna_ports

    @num_antenna_ports.setter
    def num_antenna_ports(self, value: int) -> None:
        if value not in (1, 2, 4):
            raise ValueError("num_antenna_ports must be in {1, 2, 4}")
        self._num_antenna_ports = value

    @property
    def mapping_type(self) -> str:
        self._ifndef("mapping_type", "A")
        return self._mapping_type

    @mapping_type.setter
    def mapping_type(self, value: str) -> None:
        if value not in ("A", "B"):
            raise ValueError("mapping_type must be 'A' or 'B'")
        self._mapping_type = value

    @property
    def symbol_allocation(self) -> list[int]:
        self._ifndef("symbol_allocation", [0, 14])
        return self._symbol_allocation

    @symbol_allocation.setter
    def symbol_allocation(self, value: list[int] | tuple[int, int]) -> None:
        if len(value) != 2:
            raise ValueError("symbol_allocation must have length 2")
        self._symbol_allocation = [int(value[0]), int(value[1])]

    @property
    def n_rnti(self) -> int:
        self._ifndef("n_rnti", 1)
        return self._n_rnti

    @n_rnti.setter
    def n_rnti(self, value: int) -> None:
        if value not in range(65536):
            raise ValueError("n_rnti must be in [0, 65535]")
        self._n_rnti = value

    @property
    def precoding(self) -> str:
        self._ifndef("precoding", "non-codebook")
        return self._precoding

    @precoding.setter
    def precoding(self, value: str) -> None:
        if value not in ("non-codebook", "codebook"):
            raise ValueError("precoding must be 'non-codebook' or 'codebook'")
        self._precoding = value

    @property
    def transform_precoding(self) -> bool:
        self._ifndef("transform_precoding", False)
        return self._transform_precoding

    @transform_precoding.setter
    def transform_precoding(self, value: bool) -> None:
        if not isinstance(value, bool):
            raise TypeError("transform_precoding must be bool")
        if value:
            raise NotImplementedError("Transform precoding is not implemented")
        self._transform_precoding = value

    @property
    def tpmi(self) -> int:
        self._ifndef("tpmi", 0)
        return self._tpmi

    @tpmi.setter
    def tpmi(self, value: int) -> None:
        if value not in range(28):
            raise ValueError("tpmi must be in [0, 27]")
        self._tpmi = value

    # ------------------------------------------------------------------
    # Read-only derived properties
    # ------------------------------------------------------------------

    @property
    def l_0(self) -> int:
        return self.dmrs.type_a_position if self.mapping_type == "A" else 0

    @property
    def l_d(self) -> int:
        return self.symbol_allocation[1]

    @property
    def l_ref(self) -> int:
        return 0 if self.mapping_type == "A" else self.symbol_allocation[0]

    @property
    def l_prime(self) -> list[int]:
        return [0] if self.dmrs.length == 1 else [0, 1]

    @property
    def l_bar(self) -> list[int]:
        """DMRS symbol positions l_bar (3GPP TS 38.211 Tables 6.4.1.1.3-3/4)."""
        l_0 = self.l_0
        ind = 0 if self.l_d < 4 else self.l_d - 3
        if self.mapping_type == "A":
            if self.dmrs.length == 1:
                table = [
                    [[], [], [], []],
                    [[l_0], [l_0], [l_0], [l_0]],
                    [[l_0], [l_0], [l_0], [l_0]],
                    [[l_0], [l_0], [l_0], [l_0]],
                    [[l_0], [l_0], [l_0], [l_0]],
                    [[l_0], [l_0, 7], [l_0, 7], [l_0, 7]],
                    [[l_0], [l_0, 7], [l_0, 7], [l_0, 7]],
                    [[l_0], [l_0, 9], [l_0, 6, 9], [l_0, 6, 9]],
                    [[l_0], [l_0, 9], [l_0, 6, 9], [l_0, 6, 9]],
                    [[l_0], [l_0, 9], [l_0, 6, 9], [l_0, 5, 8, 11]],
                    [[l_0], [l_0, 11], [l_0, 7, 11], [l_0, 5, 8, 11]],
                    [[l_0], [l_0, 11], [l_0, 7, 11], [l_0, 5, 8, 11]],
                ]
            else:
                table = [
                    [[], []],
                    [[l_0], [l_0]],
                    [[l_0], [l_0]],
                    [[l_0], [l_0]],
                    [[l_0], [l_0]],
                    [[l_0], [l_0]],
                    [[l_0], [l_0]],
                    [[l_0], [l_0, 8]],
                    [[l_0], [l_0, 8]],
                    [[l_0], [l_0, 8]],
                    [[l_0], [l_0, 10]],
                    [[l_0], [l_0, 10]],
                ]
        else:
            if self.dmrs.length == 1:
                table = [
                    [[l_0], [l_0], [l_0], [l_0]],
                    [[l_0], [l_0], [l_0], [l_0]],
                    [[l_0], [l_0, 4], [l_0, 4], [l_0, 4]],
                    [[l_0], [l_0, 4], [l_0, 4], [l_0, 4]],
                    [[l_0], [l_0, 4], [l_0, 4], [l_0, 4]],
                    [[l_0], [l_0, 6], [l_0, 3, 6], [l_0, 3, 6]],
                    [[l_0], [l_0, 6], [l_0, 3, 6], [l_0, 3, 6]],
                    [[l_0], [l_0, 8], [l_0, 4, 8], [l_0, 3, 6, 9]],
                    [[l_0], [l_0, 8], [l_0, 4, 8], [l_0, 3, 6, 9]],
                    [[l_0], [l_0, 10], [l_0, 5, 10], [l_0, 3, 6, 9]],
                    [[l_0], [l_0, 10], [l_0, 5, 10], [l_0, 3, 6, 9]],
                    [[l_0], [l_0, 10], [l_0, 5, 10], [l_0, 3, 6, 9]],
                ]
            else:
                table = [
                    [[], []],
                    [[], []],
                    [[l_0], [l_0]],
                    [[l_0], [l_0]],
                    [[l_0], [l_0]],
                    [[l_0], [l_0, 5]],
                    [[l_0], [l_0, 5]],
                    [[l_0], [l_0, 7]],
                    [[l_0], [l_0, 7]],
                    [[l_0], [l_0, 9]],
                    [[l_0], [l_0, 9]],
                    [[l_0], [l_0, 9]],
                ]
        return table[ind][self.dmrs.additional_position]

    @property
    def l(self) -> list[int]:
        return [lb + lp for lb in self.l_bar for lp in self.l_prime]

    @property
    def n(self) -> list[int]:
        step = 4 if self.dmrs.config_type == 1 else 6
        return list(range(self.num_resource_blocks * 12 // step))

    @property
    def dmrs_symbol_indices(self) -> list[int]:
        return [sym + self.l_ref for sym in self.l]

    @property
    def num_resource_blocks(self) -> int:
        return self.carrier.n_size_grid if self.n_size_bwp is None else self.n_size_bwp

    @property
    def num_subcarriers(self) -> int:
        return 12 * self.num_resource_blocks

    @property
    def num_res_per_prb(self) -> int:
        num_dmrs = len(self.dmrs_symbol_indices)
        num_data = self.symbol_allocation[1] - num_dmrs
        per_cdm = 6 if self.dmrs.config_type == 1 else 4
        num_res_dmrs = 12 - per_cdm * self.dmrs.num_cdm_groups_without_data
        return num_data * 12 + num_dmrs * num_res_dmrs

    @property
    def dmrs_mask(self) -> np.ndarray:
        """Boolean mask `[num_subcarriers, num_symbols_per_slot]` (`True` = no data)."""
        mask = np.zeros((self.num_subcarriers, self.carrier.num_symbols_per_slot), dtype=bool)
        num_cdm = self.dmrs.num_cdm_groups_without_data
        if self.dmrs.config_type == 1:
            cdm_ind = np.stack([np.arange(i, 12, 2) for i in range(num_cdm)], axis=1)
        else:
            cdm_ind = np.stack([np.array([0, 1, 6, 7]) + 2 * i for i in range(num_cdm)], axis=1)
        for sym in self.dmrs_symbol_indices:
            for rb in range(self.num_resource_blocks):
                for g in range(num_cdm):
                    mask[cdm_ind[:, g] + 12 * rb, sym] = True
        return mask

    @property
    def dmrs_grid(self) -> np.ndarray:
        """Unprecoded DMRS resource grid `[num_dmrs_ports, num_subcarriers, num_symbols_per_slot]`."""
        self.check_config()
        reset_ports = False
        if len(self.dmrs.dmrs_port_set) == 0:
            self.dmrs.dmrs_port_set = list(range(self.num_layers))
            reset_ports = True

        a_tilde = np.zeros(
            (len(self.dmrs.dmrs_port_set), self.num_subcarriers, self.carrier.num_symbols_per_slot),
            dtype=complex,
        )
        w_f = self.dmrs.w_f
        w_t = self.dmrs.w_t
        deltas = self.dmrs.deltas
        for l_bar in self.l_bar:
            for l_prime in self.l_prime:
                sym = self.l_ref + l_bar + l_prime
                c = generate_prng_seq(2 * self.num_subcarriers, c_init=self.c_init(sym))
                r = (1.0 / np.sqrt(2.0)) * ((1.0 - 2.0 * c[::2]) + 1j * (1.0 - 2.0 * c[1::2]))
                for j_ind in range(len(self.dmrs.dmrs_port_set)):
                    for n_idx in self.n:
                        for k_prime in (0, 1):
                            if self.dmrs.config_type == 1:
                                k = 4 * n_idx + 2 * k_prime + deltas[j_ind]
                            else:
                                k = 6 * n_idx + k_prime + deltas[j_ind]
                            a_tilde[j_ind, k, sym] = (
                                r[2 * n_idx + k_prime] * w_f[k_prime, j_ind] * w_t[l_prime, j_ind]
                            )
        a = self.dmrs.beta * a_tilde
        if reset_ports:
            self.dmrs.dmrs_port_set = []
        return a

    @property
    def dmrs_grid_precoded(self) -> np.ndarray | None:
        """Precoded DMRS grid, or `None` for non-codebook precoding."""
        if self.precoding == "non-codebook":
            return None
        w = self.precoding_matrix[None, None, :, :]
        a = np.transpose(self.dmrs_grid, (1, 2, 0))[..., None]
        return np.transpose(np.squeeze(np.matmul(w, a), axis=-1), (2, 0, 1))

    @property
    def precoding_matrix(self) -> np.ndarray | None:
        """Codebook precoding matrix W `[num_antenna_ports, num_layers]` (38.211 Tables 6.3.1.5-1..7)."""
        if self.precoding == "non-codebook" or self.num_antenna_ports == 1:
            return None
        w = None
        if self.num_layers == 1:
            if self.num_antenna_ports == 2:
                w = np.zeros((6, 2, 1), dtype=complex)
                w[:, 0, 0] = [1, 0, 1, 1, 1, 1]
                w[:, 1, 0] = [0, 1, 1, -1, 1j, -1j]
                w /= np.sqrt(2.0)
            elif self.num_antenna_ports == 4:
                w = np.zeros((28, 4, 1), dtype=complex)
                w[:8, 0, 0] = [1, 0, 0, 0, 1, 1, 1, 1]
                w[:8, 1, 0] = [0, 1, 0, 0, 0, 0, 0, 0]
                w[:8, 2, 0] = [0, 0, 1, 0, 1, -1, 1j, -1j]
                w[:8, 3, 0] = [0, 0, 0, 1, 0, 0, 0, 0]
                w[8:16, 0, 0] = [0, 0, 0, 0, 1, 1, 1, 1]
                w[8:16, 1, 0] = [1, 1, 1, 1, 1, 1, 1, 1]
                w[8:16, 2, 0] = [0, 0, 0, 0, 1, 1j, -1, -1j]
                w[8:16, 3, 0] = [1, -1, 1j, -1j, 1, 1j, -1, -1j]
                w[16:24, 0, 0] = [1, 1, 1, 1, 1, 1, 1, 1]
                w[16:24, 1, 0] = [1j, 1j, 1j, 1j, -1, -1, -1, -1]
                w[16:24, 2, 0] = [1, 1j, -1, -1j, 1, 1j, -1, -1j]
                w[16:24, 3, 0] = [1j, -1, -1j, 1, -1, -1j, 1, 1j]
                w[24:28, 0, 0] = [1, 1, 1, 1]
                w[24:28, 1, 0] = [-1j, -1j, -1j, -1j]
                w[24:28, 2, 0] = [1, 1j, -1, -1j]
                w[24:28, 3, 0] = [-1j, 1, 1j, -1]
                w /= 2.0
        elif self.num_layers == 2:
            if self.num_antenna_ports == 2:
                w = np.zeros((3, 2, 2), dtype=complex)
                w[0] = np.array([[1, 0], [0, 1]], dtype=complex) / np.sqrt(2.0)
                w[1] = np.array([[1, 1], [1, -1]], dtype=complex) / 2.0
                w[2] = np.array([[1, 1], [1j, -1j]], dtype=complex) / 2.0
            elif self.num_antenna_ports == 4:
                w = np.zeros((22, 4, 2), dtype=complex)
                w[0] = [[1, 0], [0, 1], [0, 0], [0, 0]]
                w[1] = [[1, 0], [0, 0], [0, 1], [0, 0]]
                w[2] = [[1, 0], [0, 0], [0, 0], [0, 1]]
                w[3] = [[0, 0], [1, 0], [0, 1], [0, 0]]
                w[4] = [[0, 0], [1, 0], [0, 0], [0, 1]]
                w[5] = [[0, 0], [0, 0], [1, 0], [0, 1]]
                w[6] = [[1, 0], [0, 1], [1, 0], [0, -1j]]
                w[7] = [[1, 0], [0, 1], [1, 0], [0, 1j]]
                w[8] = [[1, 0], [0, 1], [-1j, 0], [0, 1]]
                w[9] = [[1, 0], [0, 1], [-1j, 0], [0, -1]]
                w[10] = [[1, 0], [0, 1], [-1, 0], [0, -1j]]
                w[11] = [[1, 0], [0, 1], [-1, 0], [0, 1j]]
                w[12] = [[1, 0], [0, 1], [1j, 0], [0, 1]]
                w[13] = [[1, 0], [0, 1], [1j, 0], [0, -1]]
                w[:14] /= 2.0
                w[14] = [[1, 1], [1, 1], [1, -1], [1, -1]]
                w[15] = [[1, 1], [1, 1], [1j, -1j], [1j, -1j]]
                w[16] = [[1, 1], [1j, 1j], [1, -1], [1j, -1j]]
                w[17] = [[1, 1], [1j, 1j], [1j, -1j], [-1, 1]]
                w[18] = [[1, 1], [-1, -1], [1, -1], [-1, 1]]
                w[19] = [[1, 1], [-1, -1], [1j, -1j], [-1j, 1j]]
                w[20] = [[1, 1], [-1j, -1j], [1, -1], [-1j, 1j]]
                w[21] = [[1, 1], [-1j, -1j], [1j, -1j], [1, -1]]
                w[14:] /= 2.0 * np.sqrt(2.0)
        elif self.num_layers == 3 and self.num_antenna_ports == 4:
            w = np.zeros((7, 4, 3), dtype=complex)
            w[0] = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]
            w[1] = [[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]]
            w[2] = [[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, 0, 1]]
            w[:3] /= 2.0
            w[3] = [[1, 1, 1], [1, -1, 1], [1, 1, -1], [1, -1, -1]]
            w[4] = [[1, 1, 1], [1, -1, 1], [1j, 1j, -1j], [1j, -1j, -1j]]
            w[5] = [[1, 1, 1], [-1, 1, -1], [1, 1, -1], [-1, 1, 1]]
            w[6] = [[1, 1, 1], [-1, 1, -1], [1j, 1j, -1j], [-1j, 1j, 1j]]
            w[3:] /= 2.0 * np.sqrt(3.0)
        elif self.num_layers == 4 and self.num_antenna_ports == 4:
            w = np.zeros((5, 4, 4), dtype=complex)
            w[0] = np.eye(4, dtype=complex) / 2.0
            w[1] = np.array(
                [[1, 1, 0, 0], [0, 0, 1, 1], [1, -1, 0, 0], [0, 0, 1, -1]], dtype=complex
            ) / (2.0 * np.sqrt(2.0))
            w[2] = np.array(
                [[1, 1, 0, 0], [0, 0, 1, 1], [1j, -1j, 0, 0], [0, 0, 1j, -1j]], dtype=complex
            ) / (2.0 * np.sqrt(2.0))
            w[3] = np.array(
                [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=complex
            ) / 4.0
            w[4] = np.array(
                [[1, 1, 1, 1], [1, -1, 1, -1], [1j, 1j, -1j, -1j], [1j, -1j, -1j, 1j]],
                dtype=complex,
            ) / 4.0
        return None if w is None else w[self.tpmi]

    @property
    def num_ov(self) -> int:
        return 0

    @property
    def num_coded_bits(self) -> int:
        n_re = (self.num_res_per_prb - self.num_ov) * self.num_resource_blocks
        return int(self.tb.tb_scaling * self.tb.num_bits_per_symbol * self.num_layers * n_re)

    @property
    def tb_size(self) -> int:
        n_re_per_prb = self.num_res_per_prb - self.num_ov
        n_re = min(156, n_re_per_prb) * self.num_resource_blocks
        target_tb_size = int(
            self.tb.target_coderate * self.tb.tb_scaling * n_re
            * self.tb.num_bits_per_symbol * self.num_layers
        )
        tb_size, *_ = calculate_tb_size(
            target_tb_size=target_tb_size,
            num_coded_bits=self.num_coded_bits,
            target_coderate=self.tb.target_coderate,
            modulation_order=self.tb.num_bits_per_symbol,
            verbose=False,
        )
        return int(tb_size.item())

    def c_init(self, l: int) -> int:
        """PRNG seed c_init (3GPP TS 38.211 Section 6.4.1.1.1.1)."""
        n_scid_bar = self.dmrs.n_scid
        n_id = self.carrier.n_cell_id if self.dmrs.n_id is None else self.dmrs.n_id[n_scid_bar]
        val = (
            (1 << 17) * (self.carrier.num_symbols_per_slot * self.carrier.slot_number + l + 1)
            * (2 * n_id + 1)
            + 2 * n_id + n_scid_bar
        ) % (1 << 31)
        return int(val)

    def show(self) -> None:
        self.carrier.show()
        Config.show(self)
        self.dmrs.show()
        self.tb.show()

    def check_config(self) -> bool:
        self.carrier.check_config()
        self.dmrs.check_config()
        if self.transform_precoding:
            raise NotImplementedError("Transform precoding is not implemented")
        if self.precoding == "codebook":
            if len(self.dmrs.dmrs_port_set) > 0 and len(self.dmrs.dmrs_port_set) != self.num_layers:
                raise ValueError("num_layers must equal the number of DMRS ports")
            if self.num_layers > self.num_antenna_ports:
                raise ValueError("num_layers must be <= num_antenna_ports")
            if self.num_antenna_ports < 2:
                raise ValueError("precoding requires two or more antenna ports")
        else:
            if self.num_layers != self.num_antenna_ports:
                raise ValueError("num_layers must equal num_antenna_ports")

        if self.dmrs.length == 1:
            if self.mapping_type == "A" and self.symbol_allocation[1] < 4:
                raise ValueError("Symbol allocation is too short")
        else:
            if self.dmrs.additional_position >= 2:
                raise ValueError("dmrs.additional_position must be < 2 for dmrs.length == 2")
            if self.mapping_type == "A" and self.l_d == 4 and self.dmrs.type_a_position != 2:
                raise ValueError("dmrs.type_a_position must be 2 for mapping A, length 2, l_d 4")
            if self.symbol_allocation[1] < 4:
                raise ValueError("Symbol allocation too short")
            if self.mapping_type == "B" and self.symbol_allocation[1] < 5:
                raise ValueError("Symbol allocation too short for mapping B, dmrs.length == 2")

        if self.mapping_type == "A" and self.dmrs.additional_position == 3 and self.dmrs.type_a_position != 2:
            raise ValueError("additional_position=3 only allowed for type_a_position=2")

        tpmi_limits = {(1, 2): 6, (1, 4): 28, (2, 2): 3, (2, 4): 22, (3, 4): 7, (4, 4): 5}
        limit = tpmi_limits.get((self.num_layers, self.num_antenna_ports))
        if limit is not None and self.tpmi not in range(limit):
            raise ValueError(f"tpmi must be in [0, {limit - 1}]")

        max_len = 14 if self.carrier.cyclic_prefix == "normal" else 12
        if self.mapping_type == "A":
            if self.symbol_allocation[0] != 0:
                raise ValueError("symbol_allocation[0] must be 0 for mapping_type A")
            if not 4 <= self.symbol_allocation[1] <= max_len:
                raise ValueError(f"symbol_allocation[1] must be in [4, {max_len}]")
        else:
            if not 0 <= self.symbol_allocation[0] <= 13:
                raise ValueError("symbol_allocation[0] must be in [0, 13] for mapping_type B")
            if not 1 <= self.symbol_allocation[1] <= max_len:
                raise ValueError(f"symbol_allocation[1] must be in [1, {max_len}]")
        if self.symbol_allocation[0] + self.symbol_allocation[1] > max_len:
            raise ValueError(f"symbol_allocation[0] + [1] must be <= {max_len}")

        if self.tb.channel_type != "PUSCH":
            raise ValueError("tb.channel_type must be 'PUSCH'")
        if len(self.dmrs.dmrs_port_set) > 0 and self.num_layers != len(self.dmrs.dmrs_port_set):
            raise ValueError("num_layers must equal the number of DMRS ports")
        return True


def check_pusch_configs(pusch_configs: list[PUSCHConfig]) -> dict[str, Any]:
    """Validate a list of `PUSCHConfig` instances and extract common parameters."""
    if not isinstance(pusch_configs, list) or not pusch_configs:
        raise ValueError("pusch_configs must be a non-empty list of PUSCHConfig")
    for cfg in pusch_configs:
        if not isinstance(cfg, PUSCHConfig):
            raise TypeError("All elements must be instances of PUSCHConfig")
        cfg.check_config()

    pc = pusch_configs[0]
    carrier = pc.carrier

    common_checks = [
        ("num_layers", lambda c: c.num_layers),
        ("num_antenna_ports", lambda c: c.num_antenna_ports),
        ("precoding", lambda c: c.precoding),
        ("transform_precoding", lambda c: c.transform_precoding),
        ("mapping_type", lambda c: c.mapping_type),
        ("symbol_allocation", lambda c: tuple(c.symbol_allocation)),
        ("n_size_bwp", lambda c: c.n_size_bwp),
        ("n_start_bwp", lambda c: c.n_start_bwp),
        ("carrier.cyclic_prefix", lambda c: c.carrier.cyclic_prefix),
        ("carrier.subcarrier_spacing", lambda c: c.carrier.subcarrier_spacing),
        ("carrier.n_size_grid", lambda c: c.carrier.n_size_grid),
        ("carrier.n_start_grid", lambda c: c.carrier.n_start_grid),
        ("carrier.slot_number", lambda c: c.carrier.slot_number),
        ("carrier.frame_number", lambda c: c.carrier.frame_number),
        ("tb.mcs_table", lambda c: c.tb.mcs_table),
        ("tb.mcs_index", lambda c: c.tb.mcs_index),
        ("dmrs.config_type", lambda c: c.dmrs.config_type),
        ("dmrs.length", lambda c: c.dmrs.length),
        ("dmrs.additional_position", lambda c: c.dmrs.additional_position),
        ("dmrs.num_cdm_groups_without_data", lambda c: c.dmrs.num_cdm_groups_without_data),
        ("num_resource_blocks", lambda c: c.num_resource_blocks),
        ("num_subcarriers", lambda c: c.num_subcarriers),
        ("num_ofdm_symbols", lambda c: c.l_d),
        ("num_coded_bits", lambda c: c.num_coded_bits),
        ("tb_size", lambda c: c.tb_size),
        ("dmrs_mask", lambda c: c.dmrs_mask),
    ]
    if pc.mapping_type == "A":
        common_checks.append(("dmrs.type_a_position", lambda c: c.dmrs.type_a_position))

    expected = [(name, fn, fn(pc)) for name, fn in common_checks]
    for idx, cfg in enumerate(pusch_configs[1:], start=1):
        for name, fn, exp in expected:
            act = fn(cfg)
            ok = np.array_equal(act, exp) if isinstance(exp, np.ndarray) else (act == exp)
            if not ok:
                raise ValueError(f"pusch_configs[{idx}].{name} must match pusch_configs[0]")

    subcarrier_spacing = pc.carrier.subcarrier_spacing * 1e3
    bandwidth = pc.num_subcarriers * subcarrier_spacing
    params: dict[str, Any] = {
        "num_bits_per_symbol": int(pc.tb.num_bits_per_symbol),
        "num_tx": len(pusch_configs),
        "num_layers": pc.num_layers,
        "num_subcarriers": pc.num_subcarriers,
        "num_ofdm_symbols": pc.symbol_allocation[1],
        "subcarrier_spacing": subcarrier_spacing,
        "num_antenna_ports": pc.num_antenna_ports,
        "precoding": pc.precoding,
        "precoding_matrices": [],
        "pusch_config": pc,
        "carrier_config": carrier,
        "num_coded_bits": pc.num_coded_bits,
        "target_coderate": float(pc.tb.target_coderate),
        "n_id": [],
        "n_rnti": [],
        "tb_size": pc.tb_size,
        "dmrs_length": pc.dmrs.length,
        "dmrs_additional_position": pc.dmrs.additional_position,
        "num_cdm_groups_without_data": pc.dmrs.num_cdm_groups_without_data,
        "bandwidth": bandwidth,
        "cyclic_prefix_length": int(np.ceil(carrier.cyclic_prefix_length * bandwidth)),
    }
    for cfg in pusch_configs:
        if params["precoding"] == "codebook":
            params["precoding_matrices"].append(cfg.precoding_matrix)
        params["n_id"].append(cfg.carrier.n_cell_id if cfg.tb.n_id is None else cfg.tb.n_id)
        params["n_rnti"].append(cfg.n_rnti)
    return params

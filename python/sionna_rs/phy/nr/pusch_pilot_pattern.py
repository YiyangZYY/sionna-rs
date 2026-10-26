"""PUSCH pilot pattern for 5G NR.

Follows `sionna/phy/nr/pusch_pilot_pattern.py` in Sionna 2.2.1 (kind a, plain PyTorch).
"""

from collections.abc import Sequence
import warnings

import numpy as np
import torch

from sionna_rs.phy.nr.pusch_config import PUSCHConfig
from sionna_rs.phy.ofdm import PilotPattern

__all__ = ["PUSCHPilotPattern"]


class PUSCHPilotPattern(PilotPattern):
    """OFDM `PilotPattern` constructed from one or more `PUSCHConfig` instances."""

    def __init__(
        self,
        pusch_configs: PUSCHConfig | Sequence[PUSCHConfig],
        dtype: torch.dtype = torch.complex64,
        device: torch.device | str | None = None,
    ) -> None:
        if isinstance(pusch_configs, PUSCHConfig):
            configs = [pusch_configs]
        elif isinstance(pusch_configs, Sequence):
            configs = list(pusch_configs)
            for c in configs:
                if not isinstance(c, PUSCHConfig):
                    raise TypeError("Each element of pusch_configs must be a PUSCHConfig")
        else:
            raise ValueError("Invalid value for pusch_configs")

        num_tx = len(configs)
        num_streams_per_tx = configs[0].num_layers
        num_subcarriers = configs[0].dmrs_grid[0].shape[0]
        num_ofdm_symbols = configs[0].l_d
        precoding = configs[0].precoding
        num_pilots = int(np.sum(configs[0].dmrs_mask))
        dmrs_ports: list[int] = []

        for cfg in configs:
            if cfg.num_layers != num_streams_per_tx:
                raise ValueError("All pusch_configs must have the same number of layers")
            if cfg.dmrs_grid[0].shape[0] != num_subcarriers:
                raise ValueError("All pusch_configs must have the same number of subcarriers")
            if cfg.l_d != num_ofdm_symbols:
                raise ValueError("All pusch_configs must have the same number of OFDM symbols")
            if cfg.precoding != precoding:
                raise ValueError("All pusch_configs must have the same precoding method")
            if int(np.sum(cfg.dmrs_mask)) != num_pilots:
                raise ValueError("All pusch_configs must have the same number of masked REs")
            for port in cfg.dmrs.dmrs_port_set:
                if port in dmrs_ports:
                    warnings.warn(
                        f"DMRS port {port} used by multiple transmitters",
                        UserWarning,
                        stacklevel=2,
                    )
            dmrs_ports += cfg.dmrs.dmrs_port_set

        mask = np.zeros((num_tx, num_streams_per_tx, num_ofdm_symbols, num_subcarriers), dtype=bool)
        pilots = np.zeros((num_tx, num_streams_per_tx, num_pilots), dtype=complex)
        for i, cfg in enumerate(configs):
            ind0, ind1 = cfg.symbol_allocation
            dmrs_mask_slice = np.transpose(cfg.dmrs_mask[:, ind0 : ind0 + ind1])
            dmrs_grid_full = cfg.dmrs_grid
            for j in range(num_streams_per_tx):
                mask[i, j] = dmrs_mask_slice
                grid_j = np.transpose(dmrs_grid_full[j, :, ind0 : ind0 + ind1])
                pilots[i, j] = grid_j[np.where(mask[i, j])]

        super().__init__(
            torch.tensor(mask, dtype=torch.bool, device=device),
            torch.tensor(pilots, dtype=dtype, device=device),
            normalize=False,
        )

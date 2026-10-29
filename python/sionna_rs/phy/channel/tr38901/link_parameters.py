"""The TR 38.901 Table 7.5-6 parameter tables, and the column each link reads.

The tables live in `data/<version>/<Scenario>_{LoS,NLoS,O2I}.json`, copied from
Sionna 2.2.1. Most entries are plain numbers; the delay and angle-spread moments
are frequency dependent, given as `a * log10(b + fc) + c` with `fc` in GHz, and
the cluster delay spread `cDS` as `max(a, b - c * log10(fc))`.

`SystemLevelScenario.get_param` turns the three columns this returns into one
value per link.
"""

import json
from pathlib import Path

import torch
from torch import Tensor

__all__ = ["LinkParameters"]

_DATA_DIR = Path(__file__).parent / "data"
_VERSION_DIRS = {"16.1": "v16_1", "19.2": "v19_2"}
_LOG_LINEAR_PARAMS = frozenset(
    ("muDS", "sigmaDS", "muASD", "sigmaASD", "muASA", "sigmaASA", "muZSA", "sigmaZSA")
)


class LinkParameters:
    """The LoS, NLoS and O2I parameter columns of one scenario."""

    def __init__(self, los_file: str, nlos_file: str, o2i_file: str, spec_version: str):
        if spec_version not in _VERSION_DIRS:
            raise ValueError(f"spec_version must be '16.1' or '19.2', got {spec_version!r}")
        self.los, self.nlos, self.o2i = (
            self._load(name, spec_version) for name in (los_file, nlos_file, o2i_file)
        )

    def columns(self, name: str, fc_ghz: Tensor | None = None) -> tuple:
        """The value of parameter `name` in each of the three columns.

        A frequency-dependent parameter needs `fc_ghz`, already clipped to the
        range its scenario's tables cover.
        """
        if name in _LOG_LINEAR_PARAMS:
            return tuple(p[name + "a"] * torch.log10(p[name + "b"] + fc_ghz) + p[name + "c"]
                         for p in self._all)
        if name == "cDS":
            return tuple(torch.clamp(p["cDSb"] - p["cDSc"] * torch.log10(fc_ghz),
                                     min=p["cDSa"]) for p in self._all)
        return tuple(p[name] for p in self._all)

    def num_clusters(self) -> tuple[int, int, int]:
        """The number of clusters of a LoS, an NLoS and an indoor link."""
        return tuple(int(p["numClusters"]) for p in self._all)

    @property
    def _all(self) -> tuple[dict, dict, dict]:
        return self.los, self.nlos, self.o2i

    @staticmethod
    def _load(filename: str, spec_version: str) -> dict:
        path = _DATA_DIR / _VERSION_DIRS[spec_version] / filename
        with path.open(encoding="utf-8") as f:
            return json.load(f)

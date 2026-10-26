"""Abstract configuration base class for 5G NR blocks.

Follows `sionna/phy/nr/config.py` in Sionna 2.2.1 (kind a, plain Python).
"""

from abc import ABC
from copy import deepcopy
from typing import Any

__all__ = ["Config"]


class Config(ABC):
    """Base class for 5G NR configuration objects."""

    def __init__(self, **kwargs: Any) -> None:
        self._name = "Default Config"
        for key, value in kwargs.items():
            if key in dir(self):
                setattr(self, key, value)

    def _ifndef(self, name: str, value: Any) -> None:
        if not hasattr(self, f"_{name}"):
            setattr(self, f"_{name}", value)

    @property
    def name(self) -> str:
        """Configuration name."""
        return self._name

    def check_config(self) -> None:
        """Validate parameter consistency (overridden by subclasses)."""

    def clone(self, deep: bool = True) -> "Config":
        """Return a copy of the configuration object."""
        if deep:
            return deepcopy(self)
        return self

    def show(self) -> None:
        """Print all public properties of this configuration."""
        self.check_config()
        print(self._name)
        print("=" * len(self._name))
        for attr in dir(self):
            if attr.startswith("_") or attr in ("name", "show", "check_config", "clone"):
                continue
            val = getattr(self, attr)
            if not callable(val):
                print(f"{attr}: {val}")
        print()
